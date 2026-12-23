import os
# 在特征完整的样本中比较聚类结果，分别输出簇的统计特征和单个窗口的归属。

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

out = Path("outputs/feature-analysis")

names = ["net_turn", "closure", "direction_consistency"]

base = [f"base_{f}" for f in names]
core = [f"{s}_{f}" for s in ["short", "base"] for f in names]
multi = [f"{s}_{f}" for s in ["short", "base", "long"] for f in names]

df = ds.dataset(
    out / "features",
    format="parquet",
    partitioning="hive"
).to_table(
    columns=["window_id", "trajectory_id", "hp"] + multi
).to_pandas()

df = df.sort_values("window_id").reset_index(drop=True)
df[multi] = df[multi].replace([np.inf, -np.inf], np.nan)

if LEGACY: assert len(df) == 35180
assert df.window_id.is_unique

valid = df.dropna(subset=multi).reset_index(drop=True)

print("COMPLETE FEATURE RETRIEVAL")
print("Candidate windows:", len(valid))
print("Positive windows:", int(valid.hp.sum()))

y = valid.hp.astype(int).to_numpy()
flights = valid.trajectory_id.to_numpy()
queries = np.flatnonzero(y == 1)

results = []

for name, cols in [("Base", base), ("Multi", multi)]:
    x = StandardScaler().fit_transform(valid[cols])
    distances = cdist(x[queries], x)

    for i, q in enumerate(queries):
        distances[i, flights == flights[q]] = np.inf
        idx = np.argsort(distances[i], kind="stable")[:10]

        results.append({
            "method": name,
            "flight": flights[q],
            "P@5": y[idx[:5]].mean(),
            "P@10": y[idx].mean(),
            "Hit@10": int(y[idx].any())
        })

r = pd.DataFrame(results)
r.to_csv(out / "complete_retrieval.csv", index=False)

metrics = ["P@5", "P@10", "Hit@10"]

print(r.groupby("method")[metrics].mean().round(6))
print("\nFLIGHT MACRO")
print(r.groupby(["method", "flight"])[metrics]
      .mean().groupby("method").mean().round(6))

clean = df.dropna(subset=core).copy()

x = StandardScaler().fit_transform(clean[core])

rng = np.random.default_rng(42)
sample = rng.choice(len(x), size=2000, replace=False)

scores = []
best = None

print("\nCLUSTER EVALUATION")

for k in range(2, 7):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(x)

    sil = silhouette_score(x[sample], labels[sample])
    dbi = davies_bouldin_score(x, labels)

    scores.append({
        "k": k,
        "silhouette": sil,
        "DBI": dbi,
        "inertia": model.inertia_
    })

    print(f"K={k} Silhouette={sil:.6f} DBI={dbi:.6f}", flush=True)

    if best is None or sil > best[0]:
        best = (sil, k, labels.copy())

clean["cluster"] = best[2]

profile = clean.groupby("cluster").agg(
    windows=("hp", "size"),
    positive=("hp", "sum"),
    flights=("trajectory_id", "nunique"),
    mean_turn=("base_net_turn", "mean"),
    mean_closure=("base_closure", "mean"),
    mean_consistency=("base_direction_consistency", "mean")
)

profile["positive_rate"] = profile.positive / profile.windows

pd.DataFrame(scores).to_csv(
    out / "cluster_evaluation.csv", index=False
)

profile.to_csv(out / "cluster_profiles.csv")

clean[["window_id", "trajectory_id", "hp", "cluster"]].to_csv(
    out / "cluster_assignments.csv", index=False
)

print("\nSelected K:", best[1])
print(profile.round(4).to_string())
print("\nPATTERN_ANALYSIS_SUCCESS")
