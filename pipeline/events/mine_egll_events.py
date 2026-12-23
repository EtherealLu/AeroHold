# 合并同一航班的重叠阳性窗口，按区间端点计算并发量，并按时间段分摊等待秒数。

import os
import sys
import csv
import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])

with np.load(root / "full_final_predictions.npz") as z:
    data = {k: z[k] for k in [
        "flight", "base_lo", "base_hi",
        "rf_prediction", "final_prediction",
        "final_score", "active_index"
    ]}

if LEGACY: assert len(data["flight"]) == 357920

pred = data["final_prediction"]
if any(len(v) != len(pred) for k, v in data.items() if k != "active_index"):
    raise ValueError("Window arrays have inconsistent lengths")
if not np.isin(pred, [0, 1]).all():
    raise ValueError("Expected binary predictions")
if LEGACY: assert pred.sum() == 49615

active = set(data["active_index"].tolist())
groups = defaultdict(list)

for i in np.flatnonzero(pred):
    groups[str(data["flight"][i])].append(i)

events = []

def utc(t):
    return datetime.fromtimestamp(
        int(t), timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S")

def add_event(flight, lo, hi, ids):
    """保存左闭右开的事件区间及其来源窗口和检索复核计数。"""
    events.append({
        "event_id": f"EGLL-{len(events)+1:06d}",
        "airport": "EGLL",
        "flight": flight,
        "start_s": lo,
        "end_s_exclusive": hi,
        "start_utc": utc(lo),
        "end_utc": utc(hi),
        "duration_s": hi-lo,
        "windows": len(ids),
        "retrieved_windows": sum(i in active for i in ids),
        "changed_windows": int(np.sum(
            data["rf_prediction"][ids] != pred[ids]
        )),
        "mean_score": float(
            data["final_score"][ids].mean()
        )
    })

for flight in sorted(groups):
    indices = sorted(
        groups[flight],
        key=lambda i: data["base_lo"][i]
    )

    lo = hi = None
    ids = []

    for i in indices:
        a = int(data["base_lo"][i])
        # 窗口右端原本包含在秒级时间范围内，转为右开后再合并。
        b = int(data["base_hi"][i])+1

        assert 0 < b-a <= 600

        if lo is None:
            lo, hi, ids = a, b, [i]
        elif a <= hi:
            hi = max(hi, b)
            ids.append(i)
        else:
            add_event(flight, lo, hi, ids)
            lo, hi, ids = a, b, [i]

    if ids:
        add_event(flight, lo, hi, ids)

events.sort(key=lambda r: r["start_s"])

assert sum(e["windows"] for e in events) == int(pred.sum())

# 按小时切开跨界事件。在每个起点加一、终点减一，扫描端点即可同时得到峰值和累计架秒。
edges = defaultdict(Counter)
starts = Counter()

for e in events:
    lo = e["start_s"]
    hi = e["end_s_exclusive"]

    starts[lo//3600] += 1

    for h in range(lo//3600, (hi-1)//3600+1):
        a = max(lo, h*3600)
        b = min(hi, (h+1)*3600)

        edges[h][a] += 1
        edges[h][b] -= 1

first = int(data["base_lo"].min())//3600 if len(pred) else 0
last = int(data["base_hi"].max())//3600 if len(pred) else -1

hourly = []
daily = {}
by_hour = {}

for h in range(first, last+1):
    current = peak = seconds = 0
    previous = h*3600
    peak_time = previous

    for t, delta in sorted(edges[h].items()):
        seconds += current*(t-previous)
        current += delta

        assert current >= 0

        if current > peak:
            peak = current
            peak_time = t

        previous = t

    assert current == 0

    dt = datetime.fromtimestamp(h*3600, timezone.utc)
    day = dt.strftime("%Y-%m-%d")

    row = {
        "hour_utc": utc(h*3600),
        "event_starts": starts[h],
        "waiting_aircraft_seconds": seconds,
        "mean_concurrent": seconds/3600,
        "peak_concurrent": peak,
        "peak_time_utc": utc(peak_time) if peak else ""
    }

    hourly.append(row)

    for group, key in [(daily, day), (by_hour, dt.hour)]:
        r = group.setdefault(key, {
            "period": key,
            "event_starts": 0,
            "waiting_aircraft_seconds": 0,
            "peak_concurrent": 0,
            "observed_hours": 0
        })

        r["event_starts"] += starts[h]
        r["waiting_aircraft_seconds"] += seconds
        r["peak_concurrent"] = max(
            r["peak_concurrent"], peak
        )
        r["observed_hours"] += 1

for group in [daily, by_hour]:
    for r in group.values():
        r["waiting_aircraft_hours"] = (
            r["waiting_aircraft_seconds"]/3600
        )
        r["mean_concurrent"] = (
            r["waiting_aircraft_hours"]/r["observed_hours"]
        )

durations = np.array([
    e["duration_s"] for e in events
])

assert durations.sum() == sum(
    r["waiting_aircraft_seconds"] for r in hourly
)

assert sum(r["event_starts"] for r in hourly) == len(events)

peak = max(hourly, key=lambda r: r["peak_concurrent"],
           default={"peak_concurrent": 0, "peak_time_utc": ""})

summary = {
    "airport": "EGLL",
    "windows": len(pred),
    "positive_windows": int(pred.sum()),
    "events": len(events),
    "holding_flights": len(groups),
    "total_waiting_hours": float(durations.sum()/3600),
    "mean_duration_min": float(durations.mean()/60) if len(durations) else 0,
    "median_duration_min": float(np.median(durations)/60) if len(durations) else 0,
    "p90_duration_min": float(np.percentile(durations, 90)/60) if len(durations) else 0,
    "p95_duration_min": float(np.percentile(durations, 95)/60) if len(durations) else 0,
    "max_duration_min": float(durations.max()/60) if len(durations) else 0,
    "peak_concurrent": peak["peak_concurrent"],
    "peak_time_utc": peak["peak_time_utc"]
}

bins = [0, 6, 10, 15, 20, 30, 45, 60, np.inf]
counts, _ = np.histogram(durations/60, bins=bins)

histogram = [
    {
        "interval_min": f"{bins[i]}-{bins[i+1]}",
        "events": int(n)
    }
    for i, n in enumerate(counts)
]

period_fields = ["period", "event_starts", "waiting_aircraft_seconds", "peak_concurrent",
                 "observed_hours", "waiting_aircraft_hours", "mean_concurrent"]
for name, rows, fields in [
    ("egll_events.csv", events, ["event_id", "airport", "flight", "start_s", "end_s_exclusive",
                                "start_utc", "end_utc", "duration_s", "windows", "retrieved_windows",
                                "changed_windows", "mean_score"]),
    ("egll_hourly.csv", hourly, ["hour_utc", "event_starts", "waiting_aircraft_seconds",
                                "mean_concurrent", "peak_concurrent", "peak_time_utc"]),
    ("egll_daily.csv", list(daily.values()), period_fields),
    ("egll_hour_of_day.csv", [by_hour[h] for h in sorted(by_hour)], period_fields),
    ("egll_duration_histogram.csv", histogram, ["interval_min", "events"]),
]:
    with open(root / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

(root / "egll_event_summary.json").write_text(
    json.dumps(summary, indent=2)
)

for k, v in summary.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

print("Duration conservation: PASS")
print("Event count conservation: PASS")
print("EGLL_TEMPORAL_MINING_SUCCESS")
