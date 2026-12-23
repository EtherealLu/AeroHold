# 沿用源机场的列顺序与缩放参数生成推理向量，检查目标机场标签已被遮蔽。

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(sys.argv[1])
scaler = dict(np.load(p / "vector_scaler.npz"))

keys = ["airport", "trajectory_id", "window_id"]
cols = scaler["columns"].tolist()

df = pd.read_parquet(p / "coldstart_scores")
df = df.sort_values(keys).reset_index(drop=True)

if LEGACY: assert len(df) == 354819
assert not df.duplicated(keys).any()

# 写出向量前检查目标标签为空。后面的 -1 是缺失占位，不能当作负样本。
target = df.airport == "LFPG"

if LEGACY: assert target.sum() == 278605
assert df.loc[target, "label"].isna().all()
assert df.loc[~target, "label"].notna().all()

x = df[cols].to_numpy(dtype=float)
complete = df.complete.to_numpy(dtype=bool)

assert np.array_equal(np.isfinite(x).all(axis=1), complete)
if LEGACY: assert complete.sum() == 256516

flight = (df.airport.astype(str) + ":" +
          df.trajectory_id.astype(str)).to_numpy(dtype=str)

ref = np.load(p / "reference_vectors.npz")

assert not set(ref["flight"]) & set(flight)
assert "LFPG" not in ref["airport"]

np.savez_compressed(
    p / "coldstart_vectors.npz",
    airport=df.airport.to_numpy(dtype=str),
    flight=flight,
    window_id=df.window_id.to_numpy(dtype=str),
    base_lo=df.base_lo.to_numpy(dtype=np.int64),
    base_hi=df.base_hi.to_numpy(dtype=np.int64),
    label=df.label.fillna(-1).to_numpy(dtype=np.int8),
    complete=complete,
    vectors=((x-scaler["mean"])/scaler["std"]).astype(np.float32),
    single_score=df.single_score.to_numpy(),
    multi_score=df.multi_score.to_numpy(),
    balanced_score=df.balanced_score.to_numpy()
)

print("Evaluation windows:", len(df))
print("Complete vectors:", complete.sum())
print("Reference flight overlap: 0")
print("Target labels accessed: No")
