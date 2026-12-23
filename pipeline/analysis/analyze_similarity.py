import os
# 在不同时间尺度上检查特征质量与近邻检索结果，保留近邻标识供航迹复查。

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

out = Path("outputs/feature-analysis")

df = ds.dataset(
    out / "features",
    format="parquet",
    partitioning="hive"
).to_table().to_pandas()

df = df.sort_values("window_id").reset_index(drop=True)

if LEGACY: assert len(df) == 35180
assert df.window_id.is_unique

quality = []

for s in ["short", "base", "long"]:
    for hp in [0, 1]:
        g = df[df.hp == hp]
        missing = g[f"{s}_closure"].isna()

        quality.append({
            "scale": s,
            "holding": hp,
            "windows": len(g),
            "missing_closure": int(missing.sum()),
            "missing_rate": missing.mean(),
            "mean_coverage": g[f"{s}_coverage"].mean(),
            "gap_over_15": int((g[f"{s}_max_gap"] > 15).sum()),
            "missing_with_gap": int(
                (missing & (g[f"{s}_max_gap"] > 15)).sum()
            )
        })

quality = pd.DataFrame(quality)
quality.to_csv(out / "multiscale_quality.csv", index=False)

print(quality.round(4).to_string(index=False))

for method in ["pearson", "spearman"]:
    c = pd.read_csv(out / f"{method}.csv", index_col=0)
    pairs = []

    for i in range(len(c)):
        for j in range(i):
            pairs.append((c.index[i], c.columns[j], c.iloc[i, j]))

    print(f"\n{method.upper()} TOP CORRELATIONS")

    for a, b, v in sorted(
        pairs, key=lambda r: abs(r[2]), reverse=True
    )[:5]:
        print(a, b, round(v, 4))

names = ["net_turn", "closure", "direction_consistency"]

groups = {
    "Base": [f"base_{f}" for f in names],
    "Multi": [
        f"{s}_{f}"
        for s in ["short", "base", "long"]
        for f in names
    ]
}

queries = np.flatnonzero(df.hp.to_numpy() == 1)
flights = df.trajectory_id.to_numpy()
labels = df.hp.astype(int).to_numpy()
ids = df.window_id.to_numpy()

results = []
neighbors = []

for name, cols in groups.items():
    v = df[cols].replace([np.inf, -np.inf], np.nan)
    x = StandardScaler().fit_transform(v.fillna(v.median()))

    distances = cdist(x[queries], x, metric="euclidean")

    for i, q in enumerate(queries):
        d = distances[i]
        d[flights == flights[q]] = np.inf
        idx = np.argsort(d, kind="stable")[:10]

        results.append({
            "method": name,
            "query_flight": flights[q],
            "query_window": ids[q],
            "precision_at_5": labels[idx[:5]].mean(),
            "precision_at_10": labels[idx].mean(),
            "hit_at_10": int(labels[idx].any())
        })

        for rank, k in enumerate(idx, 1):
            neighbors.append({
                "method": name,
                "query_window": ids[q],
                "neighbor_window": ids[k],
                "neighbor_flight": flights[k],
                "rank": rank,
                "distance": float(d[k]),
                "holding": int(labels[k])
            })

r = pd.DataFrame(results)

r.to_csv(out / "retrieval_metrics.csv", index=False)

pd.DataFrame(neighbors).to_csv(
    out / "nearest_neighbors.csv", index=False
)

metrics = ["precision_at_5", "precision_at_10", "hit_at_10"]

print("\nEXACT RETRIEVAL")
print("Positive queries:", len(queries))
print("Candidate windows:", len(df))
print("Same-flight exclusion: enabled")

print(r.groupby("method")[metrics].mean().round(6))

print("\nFLIGHT-MACRO RESULTS")

print(
    r.groupby(["method", "query_flight"])[metrics]
    .mean().groupby("method").mean().round(6)
)

print("\nSIMILARITY_ANALYSIS_SUCCESS")
