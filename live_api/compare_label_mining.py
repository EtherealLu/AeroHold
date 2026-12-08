"""Check the application layer against reference labels: does mining on predicted windows
reproduce the hour-of-day waiting profile and concurrency obtained from reference windows?

Runs on all EGLL windows and on test flights only (training flights excluded).

Usage: spark-submit compare_label_mining.py outputs/full-egll-20261129T153410Z outputs/label-mining-check
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession, functions as F

ROOT = "hdfs:///user/hadoop/adsb/runs/"
SPLIT = ROOT + "split-egll-20261129T134908Z/flight_split"
FEATURES = ROOT + "geometry-egll-20261129T111238Z/features"


def events(flight, lo, hi, mask):
    groups = defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[flight[i]].append((int(lo[i]), int(hi[i]) + 1))
    out = []
    for f, iv in groups.items():
        cur = None
        for a, b in sorted(iv):
            if cur and a <= cur[1]:
                cur[1] = max(cur[1], b)
            else:
                if cur:
                    out.append(cur)
                cur = [a, b]
        out.append(cur)
    return out


def profile(ev):
    seconds = np.zeros(24)
    edges = defaultdict(int)
    for a, b in ev:
        t = a
        while t < b:
            nxt = min(b, (t // 3600 + 1) * 3600)
            seconds[(t // 3600) % 24] += nxt - t
            t = nxt
        edges[a] += 1
        edges[b] -= 1
    cur = peak = 0
    for t in sorted(edges):
        cur += edges[t]
        peak = max(peak, cur)
    return seconds / 3600, peak


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(src / "full_final_predictions.npz")
    flight, lo, hi, pred = z["flight"].astype(str), z["base_lo"], z["base_hi"], z["final_prediction"] == 1
    spark = SparkSession.builder.appName("ADSB-Label-Mining-Check").getOrCreate()
    try:
        if "label" in z.files:
            label_of = None
            y = z["label"] == 1
        else:
            lab = spark.read.parquet(FEATURES).select(
                F.col("trajectory_id").alias("flight"), F.col("window_id"), F.col("base_lo"),
                F.col("hp").cast("int").alias("hp")).toPandas()
            key = dict(zip(zip(lab.flight, lab.base_lo.astype(np.int64)), lab.hp))
            y = np.array([key[(f, int(a))] == 1 for f, a in zip(flight, lo)])
        split = spark.read.parquet(SPLIT).toPandas()
        test = set(split[split.split == "test"].trajectory_id)
    finally:
        spark.stop()

    result = {}
    for name, keep in [("all_flights", np.ones(len(flight), bool)),
                       ("test_flights_only", np.array([f in test for f in flight]))]:
        ref_h, ref_peak = profile(events(flight, lo, hi, y & keep))
        pre_h, pre_peak = profile(events(flight, lo, hi, pred & keep))
        active = (ref_h > 0) | (pre_h > 0)
        result[name] = {
            "windows": int(keep.sum()),
            "reference_waiting_hours": round(float(ref_h.sum()), 2),
            "predicted_waiting_hours": round(float(pre_h.sum()), 2),
            "relative_error_pct": round(100 * float(pre_h.sum() / ref_h.sum() - 1), 2),
            "hour_profile_pearson_r": round(float(np.corrcoef(ref_h[active], pre_h[active])[0, 1]), 4),
            "reference_peak_concurrent": int(ref_peak),
            "predicted_peak_concurrent": int(pre_peak),
            "reference_hours_by_utc_hour": [round(x, 2) for x in ref_h],
            "predicted_hours_by_utc_hour": [round(x, 2) for x in pre_h],
        }
        print(name, {k: v for k, v in result[name].items() if not k.endswith("utc_hour")})
    (out / "label_mining_check.json").write_text(json.dumps(result, indent=1))
    print("LABEL_MINING_CHECK_SUCCESS")


if __name__ == "__main__":
    main()
