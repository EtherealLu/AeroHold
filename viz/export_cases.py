# 导出伦敦城市机场的航班案例与采样点索引，供网页对照真实标签和规则预测。

import json
import math
from collections import defaultdict, Counter
from pathlib import Path
import pyarrow.dataset as ds

OUT = Path("viz/public/data")
OUT.mkdir(parents=True, exist_ok=True)

pred = ds.dataset(
    "viz/cache/predictions",
    format="parquet",
    partitioning="hive"
).to_table().to_pylist()

groups = defaultdict(list)
counts = Counter()

for w in pred:
    actual = w["hp"]
    predicted = w["predicted_hp"]
    category = (
        "TP" if actual and predicted else
        "FN" if actual else
        "FP" if predicted else "TN"
    )
    w["category"] = category
    counts[category] += 1
    groups[w["trajectory_id"]].append(w)

positive = sorted(
    k for k, v in groups.items()
    if any(w["hp"] for w in v)
)
false_alarm = sorted(
    k for k, v in groups.items()
    if not any(w["hp"] for w in v)
    and any(w["predicted_hp"] for w in v)
)
normal = sorted(
    k for k, v in groups.items()
    if not any(w["hp"] or w["predicted_hp"] for w in v)
)

selected = positive + false_alarm[:15] + normal[:15]
tracks = defaultdict(dict)

def number(v):
    return round(v, 6) if v is not None and math.isfinite(v) else None

raw = ds.dataset("data/EGLC.parquet", format="parquet")

scanner = raw.scanner(
    columns=[
        "flight_id", "timestamp", "callsign",
        "latitude", "longitude", "altitude",
        "groundspeed", "track", "vertical_rate"
    ],
    filter=ds.field("flight_id").isin(selected),
    batch_size=65536
)

for batch in scanner.to_batches():
    for p in batch.to_pylist():
        lat = number(p["latitude"])
        lon = number(p["longitude"])
        if lat is None or lon is None or p["timestamp"] is None:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue

        t = int(p["timestamp"].timestamp())
        bucket = t // 5
        points = tracks[p["flight_id"]]

        if bucket not in points or t < points[bucket][0]:
            points[bucket] = [
                t, lon, lat,
                number(p["altitude"]),
                number(p["groundspeed"]),
                number(p["track"]),
                number(p["vertical_rate"])
            ]

catalog = []

for i, fid in enumerate(selected):
    points = sorted(tracks[fid].values())
    if not points:
        continue

    windows = sorted(groups[fid], key=lambda w: w["start_s"])
    stats = Counter(w["category"] for w in windows)

    item = {
        "id": fid,
        "airport": "EGLC",
        "point_count": len(points),
        "categories": dict(stats),
        "file": f"flight_{i:03d}.json"
    }

    payload = {
        **item,
        "columns": [
            "timestamp", "longitude", "latitude",
            "altitude", "groundspeed", "track", "vertical_rate"
        ],
        "points": points,
        "windows": [
            {
                "start": w["start_s"],
                "stop": w["stop_s"],
                "category": w["category"],
                "actual": w["hp"],
                "predicted": w["predicted_hp"],
                "coverage": number(w["coverage"]),
                "turn": number(w["absolute_turn_deg"]),
                "consistency": number(w["direction_consistency"]),
                "max_gap": w["max_gap_s"]
            } for w in windows
        ]
    }

    (OUT / item["file"]).write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8"
    )
    catalog.append(item)

summary = {
    "airport": "EGLC",
    "total_windows": len(pred),
    "total_flights": len(groups),
    "confusion": dict(counts),
    "exported_flights": len(catalog),
    "sample_seconds": 5,
    "flights": catalog
}

(OUT / "index.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("EXPORT_SUCCESS")
print("Total flights:", len(groups))
print("Total windows:", len(pred))
print("Confusion matrix:", dict(counts))
print("Exported flights:", len(catalog))
print("Exported points:", sum(x["point_count"] for x in catalog))
