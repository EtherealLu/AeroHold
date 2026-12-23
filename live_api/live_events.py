"""Merge frozen-RF window predictions on API data into holding events and draw the evidence.

No labels exist for these flights: the output is a candidate list for visual review,
not an accuracy figure.

Usage: spark-submit live_events.py --prepared hdfs:///.../live-prepared --run live-infer-XXXX --out outputs/live-XXXX
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, functions as F

ROOT = "hdfs:///user/hadoop/adsb/runs"


def merge(rows):
    events = []
    for lo, hi in sorted(rows):
        if events and lo <= events[-1][1]:
            events[-1][1] = max(events[-1][1], hi)
        else:
            events.append([lo, hi])
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plots", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spark = SparkSession.builder.appName("ADSB-Live-API-Events").config(
        "spark.sql.session.timeZone", "UTC").getOrCreate()
    try:
        columns = ["trajectory_id", "base_lo", "base_hi", "complete", "rf_prediction"]
        rows = spark.read.parquet(f"{ROOT}/{a.run}/predictions").select(*columns).collect()
        pred = pd.DataFrame.from_records((r.asDict() for r in rows), columns=columns)
        positive = pred[pred.rf_prediction == 1]
        events = []
        for tid, g in positive.groupby("trajectory_id"):
            for lo, hi in merge(zip(g.base_lo.astype(int), g.base_hi.astype(int) + 1)):
                events.append({"trajectory_id": tid, "start_s": lo, "end_s_exclusive": hi,
                               "duration_min": (hi - lo) / 60})
        events.sort(key=lambda e: -e["duration_min"])
        summary = {
            "windows": int(len(pred)), "complete_windows": int(pred.complete.sum()),
            "flights": int(pred.trajectory_id.nunique()),
            "positive_windows": int(pred.rf_prediction.sum()),
            "candidate_events": len(events), "flights_with_events": len({e["trajectory_id"] for e in events}),
            "total_candidate_minutes": round(sum(e["duration_min"] for e in events), 2),
            "note": "API data without labels; candidates need visual review, no accuracy is claimed",
        }
        (out / "live_events.json").write_text(json.dumps(events, indent=1))
        (out / "live_summary.json").write_text(json.dumps(summary, indent=1))
        for k, v in summary.items():
            print(f"{k}: {v}")

        chosen = events[: a.plots]
        if chosen:
            ids = [e["trajectory_id"] for e in chosen]
            pts = spark.read.parquet(a.prepared + "/points").where(F.col("trajectory_id").isin(ids)).select(
                "trajectory_id", F.col("timestamp").cast("long").alias("t"), "latitude", "longitude").collect()
            pts = pd.DataFrame([r.asDict() for r in pts])
            cols = min(3, len(chosen))
            rows = (len(chosen) + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), squeeze=False)
            for ax, e in zip(axes.flat, chosen):
                p = pts[pts.trajectory_id == e["trajectory_id"]].sort_values("t")
                inside = (p.t >= e["start_s"]) & (p.t < e["end_s_exclusive"])
                ax.plot(p.longitude, p.latitude, color="#9aa7ad", lw=1)
                ax.plot(p.longitude[inside], p.latitude[inside], color="#d9822b", lw=2)
                ax.plot(-0.4543, 51.47, "k^", ms=6)
                start = p.t[inside].min()
                ax.set_title(f"{e['trajectory_id'].split('_')[0]}  {e['duration_min']:.1f} min\n"
                             f"{__import__('datetime').datetime.utcfromtimestamp(start):%Y-%m-%d %H:%M} UTC",
                             fontsize=9)
                ax.set_aspect(1 / 0.62)
                ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(chosen):]:
                ax.axis("off")
            fig.suptitle("Frozen RF on API-collected ADS-B near EGLL (orange = candidate holding)", fontsize=11)
            fig.tight_layout()
            fig.savefig(out / "live_candidates.png", dpi=150)
        print("LIVE_EVENTS_SUCCESS")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
