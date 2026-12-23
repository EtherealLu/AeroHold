import os
# 汇总多尺度几何特征，导出相似度矩阵及低维投影，供工作台对照航迹形态。

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import umap

from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

out = Path("outputs/feature-analysis")

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

d = ds.dataset(
    out / "features",
    format="parquet",
    partitioning="hive"
)

df = d.to_table(
    columns=["window_id", "trajectory_id", "hp"] + cols
).to_pandas()

df = df.sort_values("window_id").reset_index(drop=True)

if LEGACY: assert len(df) == 35180
assert df["window_id"].is_unique
assert int(df["hp"].sum()) == 75

df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)

print("Windows:", len(df), flush=True)
print("Positive:", int(df["hp"].sum()), flush=True)
print(df[cols].describe().round(4).to_string(), flush=True)

df[cols].describe().to_csv(out / "feature_statistics.csv")

labels = [
    f"{s}-{f}"
    for s in ["3min", "Base", "12min"]
    for f in ["Turn", "Closure", "Consistency"]
]

for method in ["pearson", "spearman"]:
    corr = df[cols].corr(method=method)
    corr.to_csv(out / f"{method}.csv")

    fig, ax = plt.subplots(figsize=(9, 8))

    im = ax.imshow(
        corr,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(9), labels, rotation=45, ha="right")
    ax.set_yticks(range(9), labels)

    for i in range(9):
        for j in range(9):
            v = corr.iloc[i, j]
            ax.text(
                j, i, f"{v:.2f}",
                ha="center", va="center",
                fontsize=9,
                color="white" if abs(v) > 0.65 else "black"
            )

    ax.set_title(f"{method.title()} correlation | 35,180 windows")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / f"{method}.png", dpi=220)
    plt.close(fig)

    print(method.upper() + "_SUCCESS", flush=True)

medians = df[cols].median()
assert medians.notna().all()

filled = df[cols].fillna(medians)
scaler = StandardScaler().fit(filled)

sample = pd.concat([
    df[df.hp == 1],
    df[df.hp == 0].sample(n=925, random_state=42)
]).reset_index(drop=True)

x = scaler.transform(sample[cols].fillna(medians))
y = sample["hp"].astype(int).to_numpy()

sample.to_csv(out / "sample_windows.csv", index=False)

euclidean = cdist(x, x, metric="euclidean")
cosine = cosine_similarity(x)

np.savez_compressed(
    out / "similarity_matrices.npz",
    euclidean=euclidean,
    cosine=cosine
)

for name, matrix, cmap in [
    ("Euclidean", euclidean, "viridis"),
    ("Cosine", cosine, "RdBu_r")
]:
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        matrix,
        cmap=cmap,
        interpolation="nearest",
        **({"vmin": -1, "vmax": 1} if name == "Cosine" else {})
    )

    ax.axhline(74.5, color="white", linewidth=1)
    ax.axvline(74.5, color="white", linewidth=1)

    ax.set_xlabel("Window index")
    ax.set_ylabel("Window index")
    ax.set_title(f"{name} matrix | 1,000 windows")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / f"{name.lower()}_matrix.png", dpi=220)
    plt.close(fig)

print("MATRIX_SUCCESS", euclidean.shape, flush=True)

models = {
    "PCA": PCA(n_components=2),
    "t-SNE": TSNE(
        n_components=2,
        perplexity=30,
        random_state=42,
        n_jobs=1
    ),
    "UMAP": umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        random_state=42,
        n_jobs=1
    )
}

results = []
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (name, model) in zip(axes, models.items()):
    start = time.perf_counter()
    z = model.fit_transform(x)
    elapsed = time.perf_counter() - start
    score = trustworthiness(x, z, n_neighbors=10)

    sample[name + "_x"] = z[:, 0]
    sample[name + "_y"] = z[:, 1]

    ax.scatter(
        z[y == 0, 0], z[y == 0, 1],
        s=9, alpha=0.35,
        color="#79909B", label="Non-holding"
    )

    ax.scatter(
        z[y == 1, 0], z[y == 1, 1],
        s=22, alpha=0.9,
        color="#BC6834", label="Holding"
    )

    ax.set_title(f"{name}\nTrustworthiness={score:.4f}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=8)

    variance = (
        float(model.explained_variance_ratio_.sum())
        if name == "PCA" else None
    )

    results.append({
        "method": name,
        "trustworthiness": score,
        "seconds": elapsed,
        "explained_variance": variance
    })

    print(
        f"{name}: Trustworthiness={score:.6f} "
        f"Time={elapsed:.3f}s",
        flush=True
    )

fig.suptitle("EGLC trajectory feature space")
fig.tight_layout()
fig.savefig(out / "embedding_comparison.png", dpi=220)
plt.close(fig)

sample.to_csv(out / "embeddings.csv", index=False)

metrics = pd.DataFrame(results)
metrics.to_csv(out / "embedding_metrics.csv", index=False)

print(metrics.to_string(index=False), flush=True)
print("HIGH_DIMENSIONAL_ANALYSIS_SUCCESS")
