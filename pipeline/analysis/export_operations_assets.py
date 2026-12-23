import os
# 从带成功标记的运行目录提取统计、区域和峰值轨迹，导出浏览器可直接读取的静态文件。

import json
import shutil
import pandas as pd
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

def latest(pattern, marker):
    paths = sorted(
        p.parent for p in Path("outputs").glob(pattern)
        if marker in p.read_text()
    )
    assert paths, pattern
    return paths[-1]

root = Path(os.environ["ADSB_FULL_DIR"]) if "ADSB_FULL_DIR" in os.environ else latest(
    "full-egll-*/database.log",
    "EVENT_DATABASE_SUCCESS"
)

evaluation = Path(os.environ["ADSB_EVAL_DIR"]) if "ADSB_EVAL_DIR" in os.environ else latest(
    "final-predict-*/evaluation.log",
    "FINAL_EVALUATION_SUCCESS"
)

src = root / "service-input"
dst = Path("viz/public/operations-assets")
dst.mkdir(parents=True, exist_ok=True)

def save(name, df):
    df.to_json(
        dst / f"{name}.json",
        orient="records",
        force_ascii=False,
        double_precision=10
    )
    print(name, df.shape)

for name in [
    "egll_hourly",
    "egll_daily",
    "egll_hour_of_day",
    "egll_duration_histogram"
]:
    save(name, pd.read_csv(root / f"{name}.csv"))

summary = json.loads(
    (root / "egll_event_summary.json").read_text()
)

if LEGACY: assert summary["events"] == 14786
if LEGACY: assert summary["peak_concurrent"] == 23

shutil.copy2(
    root / "egll_event_summary.json",
    dst / "summary.json"
)

for name, count in [
    ("spatial_grid", 1925),
    ("region_cells", 60),
    ("region_summary", 14),
    ("region_periodic", None),
    ("spatial_hour_of_day", None)
]:
    df = pd.read_parquet(src / name)

    if LEGACY and count is not None:
        assert len(df) == count

    save(name, df)

cols = [
    "event_id", "trajectory_id", "point_s",
    "latitude", "longitude",
    "altitude", "track", "groundspeed"
]

tracks = pd.read_parquet(
    src / "peak_tracks",
    columns=cols
).sort_values(["event_id", "point_s"])

if LEGACY: assert len(tracks) == 6272
assert tracks.event_id.nunique() == summary["peak_concurrent"]

save("peak_tracks", tracks)

snapshot = pd.read_parquet(
    src / "peak_snapshot",
    columns=cols + ["time_offset_s", "position_valid"]
)

assert len(snapshot) == summary["peak_concurrent"]

save("peak_snapshot", snapshot)

for name in [
    "final_metrics",
    "event_metrics",
    "retrieval_runtime"
]:
    save(name, pd.read_csv(evaluation / f"{name}.csv"))

frames = []

for prefix, name in [
    ("baseline-egll", "ADSB_BASE_RUN"),
    ("quality-egll", "ADSB_QUALITY_RUN"),
    ("hnm-egll", "ADSB_HNM_RUN"),
    ("rf-egll", "ADSB_RF_RUN"),
]:
    if name in os.environ:
        frames.append(pd.read_csv(Path("outputs") / os.environ[name] / "validation_metrics.csv"))
        continue
    files = sorted(
        Path("outputs").glob(
            prefix + "-*/validation_metrics.csv"
        )
    )

    assert files, prefix
    frames.append(pd.read_csv(files[-1]))

validation = pd.concat(frames, ignore_index=True)

save("validation_metrics", validation)

retrieval = Path(os.environ.get("ADSB_RETRIEVAL_DIR", "outputs/retrieval-egll-20261129T143237Z"))

for name in ["retrieval_summary", "retrieval_grid"]:
    save(name, pd.read_csv(retrieval / f"{name}.csv"))

print("OPERATIONS_ASSETS_SUCCESS")
