# 用参考集的均值和标准差统一九个几何特征的尺度，保存变换参数供新查询复用。

import os
import sys
import numpy as np
import pyarrow.dataset as ds
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

def read(name):
    return ds.dataset(
        root / "retrieval-input" / name,
        format="parquet"
    ).to_table().to_pandas()

ref = read("reference")
val = read("validation")

if LEGACY: assert len(ref) == 119062
if LEGACY: assert len(val) == 53596
assert ref.window_id.is_unique
assert val.window_id.is_unique

assert not set(ref.trajectory_id) & set(val.trajectory_id)

x = ref[cols].to_numpy(dtype=np.float64)
v = val[cols].to_numpy(dtype=np.float64)

assert np.isfinite(x).all()

# 仅用案例库拟合缩放参数。近乎常量的列令分母为 1，避免把浮点噪声放大。
mean = x.mean(axis=0)
std = x.std(axis=0)
std[std < 1e-12] = 1.0

x = ((x - mean) / std).astype(np.float32)
valid = np.isfinite(v).all(axis=1)

if LEGACY: assert valid.sum() == 32375
assert np.array_equal(valid, val.complete.to_numpy(dtype=bool))

v[valid] = (v[valid] - mean) / std
v[~valid] = np.nan

np.savez(
    root / "reference_vectors.npz",
    vectors=x,
    window_id=ref.window_id.to_numpy(dtype=str),
    flight=ref.trajectory_id.to_numpy(dtype=str),
    label=ref.label.to_numpy(dtype=np.int8)
)

np.savez(
    root / "validation_vectors.npz",
    vectors=v.astype(np.float32),
    window_id=val.window_id.to_numpy(dtype=str),
    flight=val.trajectory_id.to_numpy(dtype=str),
    label=val.label.to_numpy(dtype=np.int8),
    score=val.score.to_numpy(dtype=np.float64),
    complete=valid
)

np.savez(
    root / "vector_scaler.npz",
    columns=np.array(cols),
    mean=mean,
    std=std
)

print("Reference vectors:", x.shape)
print("Validation vectors:", v.shape)
print("Complete queries:", valid.sum())
print("Incomplete queries:", (~valid).sum())
print("Scaler fitted on training reference only")
print("RETRIEVAL_VECTOR_SUCCESS")
