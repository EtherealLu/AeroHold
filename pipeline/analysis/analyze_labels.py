# 从原始窗口标注统计各机场的类别分布，为核对关联前后的样本损失提供基准。

import json
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

stats = defaultdict(lambda: {
    "windows": 0,
    "positive_windows": 0,
    "negative_windows": 0,
    "invalid_labels": 0,
    "flights": set(),
    "positive_flights": set()
})

source = pq.ParquetFile("data/hp_labels.parquet")

for batch in source.iter_batches(
    batch_size=65536,
    columns=["airport", "flight_id", "hp"]
):
    for row in batch.to_pylist():
        airport = str(row["airport"]).strip().upper()
        s = stats[airport]

        s["windows"] += 1

        if row["flight_id"] is not None:
            s["flights"].add(row["flight_id"])

        if row["hp"] == True:
            s["positive_windows"] += 1
            if row["flight_id"] is not None:
                s["positive_flights"].add(row["flight_id"])
        elif row["hp"] == False:
            s["negative_windows"] += 1
        else:
            s["invalid_labels"] += 1

result = []

for airport, s in sorted(stats.items()):
    valid = s["positive_windows"] + s["negative_windows"]
    item = {
        "airport": airport,
        "windows": s["windows"],
        "positive_windows": s["positive_windows"],
        "negative_windows": s["negative_windows"],
        "invalid_labels": s["invalid_labels"],
        "flights": len(s["flights"]),
        "positive_flights": len(s["positive_flights"]),
        "positive_rate": (
            s["positive_windows"] / valid if valid else None
        )
    }
    result.append(item)

print(f"{'Airport':8s} {'Windows':>10s} {'Positive':>10s} "
      f"{'Negative':>10s} {'Flights':>9s} "
      f"{'PosFlight':>10s} {'Rate':>10s}")

for r in result:
    rate = r["positive_rate"]
    rate_text = f"{rate:.4%}" if rate is not None else "N/A"
    print(
        f"{r['airport']:8s} "
        f"{r['windows']:10,d} "
        f"{r['positive_windows']:10,d} "
        f"{r['negative_windows']:10,d} "
        f"{r['flights']:9,d} "
        f"{r['positive_flights']:10,d} "
        f"{rate_text:>10s}"
    )

out = Path("outputs/label-analysis")
out.mkdir(parents=True, exist_ok=True)

(out / "airport_distribution.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\nLABEL_ANALYSIS_SUCCESS")
