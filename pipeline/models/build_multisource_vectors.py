# 统一多机场特征顺序与尺度，分别保存参考集、验证集和后续推理需要的缩放参数。

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])
src = root / "retrieval-input"
airports = ["EGLL", "EGLC", "EIDW"]

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

keys = ["airport", "trajectory_id", "window_id"]

def load(split):
    frames = []
    for a in airports:
        df = pd.read_parquet(src / a / f"split={split}")
        df["airport"] = a
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def flight_ids(df):
    return (df.airport + ":" + df.trajectory_id).to_numpy(dtype=str)

train = load("train")
val = load("validation")

if LEGACY: assert len(train) == 353622
if LEGACY: assert len(val) == 75709
assert not set(flight_ids(train)) & set(flight_ids(val))
assert not train.duplicated(keys).any()
assert not val.duplicated(keys).any()

train = train[train.complete].sort_values(keys)

scores = pd.read_parquet(src / "Balanced-RF")
validation_count = len(val)
assert len(scores) == validation_count > 0
val = val.merge(scores[keys + ["label", "score"]],
                on=keys, validate="one_to_one")
assert len(val) == validation_count
val = val.sort_values(keys)

if LEGACY: assert len(val) == 75709
assert np.array_equal(val.hp.astype(int), val.label)

x = train[cols].to_numpy(dtype=float)
z = val[cols].to_numpy(dtype=float)
complete = val.complete.to_numpy(dtype=bool)

assert np.isfinite(x).all()
assert np.array_equal(np.isfinite(z).all(axis=1), complete)
if LEGACY: assert len(x) == 199826
if LEGACY: assert complete.sum() == 42765

mu = x.mean(axis=0)
sd = x.std(axis=0)

assert (sd > 0).all()

def save(name, df, vectors, **extra):
    np.savez_compressed(
        root / name,
        vectors=vectors.astype(np.float32),
        airport=df.airport.to_numpy(dtype=str),
        flight=flight_ids(df),
        window_id=df.window_id.to_numpy(dtype=str),
        label=df.hp.to_numpy(dtype=np.int8),
        **extra
    )

save("reference_vectors.npz", train, (x-mu)/sd)

save("validation_vectors.npz", val, (z-mu)/sd,
     complete=complete, score=val.score.to_numpy())

np.savez(root / "vector_scaler.npz",
         columns=np.array(cols), mean=mu, std=sd)

print(train.groupby("airport").hp.agg(
    windows="size", positive="sum"
).to_string())

print("Reference vectors:", len(x))
print("Validation windows:", len(val))
print("Complete validation vectors:", complete.sum())
print("Vector dimensions:", len(cols))
print("Airport-flight overlap: 0")
