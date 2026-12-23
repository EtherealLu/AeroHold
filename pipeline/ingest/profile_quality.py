# 逐文件检查原始 Parquet 字段质量，保留各机场统计量以便与清洗结果对照。

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ranges = {
    "latitude": (-90, 90),
    "lat": (-90, 90),
    "longitude": (-180, 180),
    "lon": (-180, 180),
    "track": (0, 360),
    "groundspeed": (0, float("inf"))
}

def count(mask):
    return pc.sum(pc.cast(mask, pa.int64())).as_py() or 0

rows = []

for airport in ["EGLC", "EGLL", "EIDW", "LFPG", "EHAM"]:
    pf = pq.ParquetFile(f"data/{airport}.parquet")
    n = pf.metadata.num_rows

    stats = {
        name: [0, 0, 0, 0]
        for name in pf.schema_arrow.names
    }

    for batch in pf.iter_batches(batch_size=131072):
        for name, col in zip(batch.schema.names, batch.columns):
            s = stats[name]
            s[0] += col.null_count

            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                s[1] += count(pc.equal(pc.utf8_trim_whitespace(col), ""))

            if pa.types.is_floating(col.type):
                s[2] += count(pc.invert(pc.is_finite(col)))

            if name in ranges and (
                pa.types.is_integer(col.type) or
                pa.types.is_floating(col.type)
            ):
                lo, hi = ranges[name]
                invalid = pc.or_(
                    pc.less(col, lo),
                    pc.greater(col, hi)
                )
                invalid = pc.and_(
                    invalid,
                    pc.is_finite(pc.cast(col, pa.float64()))
                )
                s[3] += count(invalid)

    print(f"\n{airport}  Records={n:,}", flush=True)
    print(f"{'Field':20s} {'Null':>10s} {'Blank':>10s} {'NaN/Inf':>10s} {'Range':>10s}")

    for name, s in stats.items():
        print(f"{name:20s} {s[0]:10d} {s[1]:10d} {s[2]:10d} {s[3]:10d}")
        rows.append([
            airport, name, n, *s,
            (s[0] + s[1] + s[2] + s[3]) / n
        ])

output = Path("outputs/quality-profile-raw.csv")
output.parent.mkdir(exist_ok=True)

with output.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "airport", "field", "records",
        "null", "blank", "nonfinite",
        "out_of_range", "invalid_rate"
    ])
    w.writerows(rows)

print("\nDATA_QUALITY_PROFILE_SUCCESS")
