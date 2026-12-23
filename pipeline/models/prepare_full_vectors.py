# 将全量预测整理为检索向量，保留窗口键和原始得分，便于复核后按航班重建事件。

import os
import sys
import numpy as np
import pyarrow.dataset as ds
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])
ref = Path(os.environ.get("ADSB_RETRIEVAL_DIR", "outputs/retrieval-egll-20261129T143237Z"))

scaler = np.load(ref / "vector_scaler.npz")
cols = scaler["columns"].tolist()

fields = [
    "airport", "trajectory_id", "window_id",
    "base_lo", "base_hi", "split",
    "label", "complete", "score"
]

df = ds.dataset(
    root / "predictions",
    format="parquet"
).to_table(columns=fields + cols).to_pandas()

if LEGACY: assert len(df) == 357920
assert df.window_id.is_unique
if LEGACY: assert df.trajectory_id.nunique() == 38550

x = df[cols].to_numpy(dtype=np.float64)
complete = np.isfinite(x).all(axis=1)

if LEGACY: assert complete.sum() == 216487
assert np.array_equal(complete, df.complete.to_numpy())

x[complete] = (
    x[complete] - scaler["mean"]
) / scaler["std"]

x[~complete] = np.nan

score = df.score.to_numpy(dtype=np.float64)

assert np.isfinite(score).all()
if LEGACY: assert (np.floor(score*100) >= 46).sum() == 46289

np.savez_compressed(
    root / "full_vectors.npz",
    vectors=x.astype(np.float32),
    airport=df.airport.to_numpy(dtype=str),
    flight=df.trajectory_id.to_numpy(dtype=str),
    window_id=df.window_id.to_numpy(dtype=str),
    base_lo=df.base_lo.to_numpy(dtype=np.int64),
    base_hi=df.base_hi.to_numpy(dtype=np.int64),
    split=df.split.to_numpy(dtype=str),
    label=df.label.to_numpy(dtype=np.int8),
    complete=complete,
    score=score
)

print("Vectors:", x.shape)
print("Complete:", complete.sum())
print("FULL_VECTOR_SUCCESS")
