import os
# 利用时间窗口和采样点估算时序连接的候选规模，比较不同分桶方案的代价。

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path("outputs/eham-infer-20261203T062637Z")

points = ds.dataset(
    p / "points", format="parquet"
).to_table(columns=[
    "trajectory_id", "timestamp", "track"
]).to_pandas()

if LEGACY: assert len(points) == 281255

points = points[points.track.between(0, 360)].copy()
points["t"] = pd.to_datetime(
    points.timestamp, utc=True
).to_numpy(dtype="datetime64[s]").astype("int64")

points["bin"] = points.t // 5

points = points.sort_values("t").drop_duplicates(
    ["trajectory_id", "bin"]
)

v = np.load(p / "vectors.npz")

windows = pd.DataFrame({
    "flight": v["flight"],
    "lo": v["base_lo"],
    "hi": v["base_hi"]
})

if LEGACY: assert len(windows) == 3532

widths = [30, 60, 120, 240, 480]
weight = 8

tracks = {
    str(f): np.sort(g.t.to_numpy())
    for f, g in points.groupby("trajectory_id")
}

rows = []

for f, g in windows.groupby("flight"):
    t = tracks[f]
    center = (g.lo.to_numpy() + g.hi.to_numpy()) // 2
    lo = center - 360
    hi = center + 359

    left = np.searchsorted(t, lo)
    right = np.searchsorted(t, hi, side="right")

    exact = int((right-left).sum())
    naive = len(t)*len(g)

    options = []

    for b in widths:
        blo = lo // b
        bhi = hi // b

        l = np.searchsorted(t, blo*b)
        r = np.searchsorted(t, (bhi+1)*b)

        candidate = int((r-l).sum())
        expanded = int((bhi-blo+1).sum())

        for j in range(len(g)):
            s = t[l[j]:r[j]]
            selected = s[(s >= lo[j]) & (s <= hi[j])]

            assert np.array_equal(
                selected, t[left[j]:right[j]]
            )

        options.append({
            "flight": f,
            "bucket_s": b,
            "naive_pairs": naive,
            "exact_pairs": exact,
            "candidate_pairs": candidate,
            "window_copies": expanded,
            "cost": candidate + weight*expanded
        })

    best = min(options, key=lambda r: r["cost"])

    for row in options:
        row["adaptive"] = row["bucket_s"] == best["bucket_s"]
        rows.append(row)

df = pd.DataFrame(rows)

fixed = df.groupby("bucket_s")[
    ["candidate_pairs", "window_copies", "cost"]
].sum()

adaptive = df[df.adaptive]

print("Flights:", windows.flight.nunique())
print("Windows:", len(windows))
print("Sampled points:", len(points))
print("Naive pairs:", adaptive.naive_pairs.sum())
print("Exact pairs:", adaptive.exact_pairs.sum())

print("\nFixed bucket comparison")
print(fixed.to_string())

print("\nAdaptive bucket distribution")
print(adaptive.bucket_s.value_counts().sort_index())

print("\nAdaptive result")
print(adaptive[
    ["candidate_pairs", "window_copies", "cost"]
].sum().to_string())

baseline = fixed.loc[120, "cost"]
optimized = adaptive.cost.sum()

print("Estimated cost reduction (%):",
      round(100*(1-optimized/baseline), 4))

print("Exact point-pair equivalence: PASS")

df.to_csv(
    p / "temporal_join_benchmark.csv", index=False
)

print("TEMPORAL_JOIN_BENCHMARK_SUCCESS")
