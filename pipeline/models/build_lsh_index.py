# 建立窗口向量的局部敏感哈希索引，保存索引输入和查询集合供检索基准复用。

import os
import sys
import csv
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.feature import BucketedRandomProjectionLSH
from pyspark.ml.functions import vector_to_array
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Vector-LSH"
).getOrCreate()

root = "hdfs:///user/hadoop/adsb/runs"
src = root + "/geometry-eglc-all-20261128T182900Z/features"
dst = root + "/" + sys.argv[1]

out = Path("outputs/feature-analysis")

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

try:
    df = spark.read.parquet(src).select(
        "window_id", "trajectory_id", "hp", *cols
    ).dropna(subset=cols)

    for c in cols:
        df = df.where(F.abs(F.col(c)) < float("inf"))

    pipeline = Pipeline(stages=[
        VectorAssembler(inputCols=cols, outputCol="vector"),
        StandardScaler(
            inputCol="vector",
            outputCol="scaled",
            withMean=True,
            withStd=True
        ),
        BucketedRandomProjectionLSH(
            inputCol="scaled",
            outputCol="hashes",
            bucketLength=1.0,
            numHashTables=8,
            seed=42
        )
    ])

    model = pipeline.fit(df)

    index = model.transform(df).select(
        "window_id", "trajectory_id", "hp",
        vector_to_array("scaled").alias("v"),
        *[
            vector_to_array(F.col("hashes")[i])[0]
            .cast("long").alias(f"h{i}")
            for i in range(8)
        ]
    )

    index.write.parquet(dst + "/index")
    model.write().save(dst + "/model")

    rows = spark.read.parquet(
        dst + "/index"
    ).orderBy("window_id").collect()

finally:
    spark.stop()

x = np.array([r.v for r in rows])
y = np.array([int(r.hp) for r in rows])
flights = np.array([str(r.trajectory_id) for r in rows])
ids = np.array([str(r.window_id) for r in rows])
h = np.array([[r[f"h{i}"] for i in range(8)] for r in rows])

if LEGACY: assert len(x) == 24087
assert y.sum() == 75

np.savez_compressed(
    out / "lsh_index.npz",
    vectors=x, hashes=h, labels=y,
    flights=flights, window_ids=ids
)

start = time.perf_counter()
tables = [defaultdict(list) for _ in range(8)]

for i in range(len(x)):
    for t in range(8):
        tables[t][h[i, t]].append(i)

build_seconds = time.perf_counter() - start

queries = np.flatnonzero(y == 1)
all_idx = np.arange(len(x))
results = []

def rank(q, candidates):
    candidates = candidates[flights[candidates] != flights[q]]
    distance = np.sum((x[candidates] - x[q]) ** 2, axis=1)
    order = np.argsort(distance, kind="stable")
    return candidates[order[:10]], len(candidates)

for q in queries:
    start = time.perf_counter()
    exact, n = rank(q, all_idx)

    results.append([
        "Exact", ids[q], n, 1.0,
        y[exact].sum() / 10,
        (time.perf_counter() - start) * 1000
    ])

    for k in [1, 2, 4, 8]:
        start = time.perf_counter()

        candidates = np.unique([
            i
            for t in range(k)
            for i in tables[t][h[q, t]]
        ]).astype(int)

        found, n = rank(q, candidates)
        elapsed = (time.perf_counter() - start) * 1000

        recall = len(set(exact) & set(found)) / 10

        results.append([
            f"LSH-{k}", ids[q], n, recall,
            y[found].sum() / 10, elapsed
        ])

with open(out / "lsh_queries.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "method", "window_id", "candidates",
        "recall_at_10", "precision_at_10", "latency_ms"
    ])
    w.writerows(results)

print("Indexed windows:", len(x))
print("Vector dimensions:", x.shape[1])
print("Positive queries:", len(queries))
print("Local index build seconds:", round(build_seconds, 6))
print()

summary = []

for method in ["Exact", "LSH-1", "LSH-2", "LSH-4", "LSH-8"]:
    a = np.array([
        r[2:] for r in results if r[0] == method
    ], dtype=float)

    summary.append([
        method, a[:, 0].mean(), a[:, 1].mean(),
        a[:, 2].mean(), np.percentile(a[:, 3], 95)
    ])

print(f"{'Method':10} {'Candidates':>12} {'Recall@10':>12} {'P@10':>10} {'P95(ms)':>12}")

for m, c, r, p, t in summary:
    print(f"{m:10} {c:12.1f} {r:12.4f} {p:10.4f} {t:12.4f}")

with open(out / "lsh_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "method", "mean_candidates",
        "recall_at_10", "precision_at_10", "p95_ms"
    ])
    w.writerows(summary)

print("VECTOR_LSH_SUCCESS")
