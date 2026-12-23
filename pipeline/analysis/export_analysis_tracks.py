# 按特征投影和近邻查询中的窗口定位原始采样点，供分析页面联动查看位置与时间。

from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyarrow.dataset as ds

src = Path("outputs/feature-analysis")
dst = Path("viz/public/analysis-assets")

embedding = pd.read_csv(src / "embeddings.csv")
neighbors = pd.read_csv(src / "milvus_neighbors.csv")

wanted = set(embedding.window_id.astype(str))
wanted.update(neighbors.query_window.astype(str))
wanted.update(neighbors.neighbor_window.astype(str))

features = ds.dataset(
    src / "features",
    format="parquet",
    partitioning="hive"
)

cols = ["window_id", "trajectory_id", "base_lo", "base_hi", "hp"]
assert set(cols).issubset(features.schema.names), features.schema

windows = features.to_table(columns=cols).to_pandas()
windows["window_id"] = windows["window_id"].astype(str)
windows["trajectory_id"] = windows["trajectory_id"].astype(str)
windows = windows[windows["window_id"].isin(wanted)].copy()

def to_seconds(series):
    s = pd.Series(series)
    if pd.api.types.is_numeric_dtype(s):
        x = pd.to_numeric(s, errors="coerce")
        m = np.nanmedian(np.abs(x))
        if np.isnan(m):
            return pd.Series(np.nan, index=s.index)
        if m >= 1e18:
            x = x / 1e9
        elif m >= 1e15:
            x = x / 1e6
        elif m >= 1e12:
            x = x / 1e3
        return pd.Series(np.floor(x), index=s.index)
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    ns = dt.astype("datetime64[ns, UTC]").astype("int64")
    return (ns // 10**9).where(dt.notna())

windows["start_s"] = to_seconds(windows["base_lo"])
windows["stop_s"] = to_seconds(windows["base_hi"])

groups = set(windows["trajectory_id"])
keys = pa.array(sorted(groups))
tracks = defaultdict(list)

pf = pq.ParquetFile("data/EGLC.parquet")

for batch in pf.iter_batches(
    batch_size=131072,
    columns=[
        "flight_id",
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "groundspeed"
    ]
):
    table = pa.Table.from_batches([batch])

    mask = pc.is_in(
        pc.cast(table["flight_id"], pa.string()),
        value_set=keys
    )

    data = table.filter(mask).to_pandas()

    if len(data) == 0:
        continue

    data["flight_id"] = data["flight_id"].astype(str)

    for flight, group in data.groupby("flight_id"):
        tracks[flight].append(group)

result = {}

for flight, group in windows.groupby("trajectory_id"):
    if flight not in tracks:
        continue

    p = pd.concat(tracks[flight], ignore_index=True)
    p["seconds"] = to_seconds(p["timestamp"])
    p = p.dropna(subset=["seconds", "latitude", "longitude"])
    p["seconds"] = p["seconds"].astype(int)
    p = p.sort_values("seconds")

    if not result:
        print("Timestamp dtype:", p.timestamp.dtype)
        print("Point range:", p.seconds.min(), p.seconds.max())
        print("Window range:", group.start_s.min(), group.stop_s.max())

    for w in group.itertuples():
        t = p[
            (p["seconds"] >= int(w.start_s)) &
            (p["seconds"] <= int(w.stop_s))
        ].copy()

        t = t.drop_duplicates(subset=["seconds"])
        t["bin"] = t["seconds"] // 5
        t = t.drop_duplicates("bin")

        values = t[
            ["seconds", "latitude", "longitude", "altitude", "groundspeed"]
        ].round(6)

        result[w.window_id] = {
            "flight": flight,
            "holding": int(w.hp),
            "start": int(w.start_s),
            "stop": int(w.stop_s),
            "points": json.loads(values.to_json(orient="values"))
        }

missing = wanted - set(result)
empty = sum(not r["points"] for r in result.values())

print("Requested windows:", len(wanted))
print("Exported windows:", len(result))
print("Missing windows:", len(missing))
print("Empty trajectories:", empty)
print("Trajectory points:", sum(len(r["points"]) for r in result.values()))

assert not missing
assert empty == 0

(dst / "window_tracks.json").write_text(
    json.dumps(result, separators=(",", ":")),
    encoding="utf-8"
)

print("ANALYSIS_TRACKS_EXPORT_SUCCESS")
