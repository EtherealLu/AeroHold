# 对同一组查询比较向量检索结果和参考排序，同时记录查询耗时及返回的近邻。

import csv
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from pymilvus import MilvusClient

out = Path("outputs/feature-analysis")
a = np.load(out / "lsh_index.npz", allow_pickle=False)

x = a["vectors"].astype(np.float32)
y = a["labels"]
ids = a["window_ids"]
flights = a["flights"]
h = a["hashes"]

_, groups = np.unique(flights, return_inverse=True)

assert x.shape == (24087, 9)
assert y.sum() == 75

db = sorted(out.glob("milvus-eglc-*.db"))[-1]
client = MilvusClient(str(db.resolve()))
name = "trajectory_hnsw"

tables = [defaultdict(list) for _ in range(8)]

for i in range(len(x)):
    for t in range(8):
        tables[t][h[i, t]].append(i)

queries = np.flatnonzero(y == 1)
all_idx = np.arange(len(x))

def rank(q, candidates):
    c = candidates[groups[candidates] != groups[q]]
    d = np.sum((x[c] - x[q]) ** 2, axis=1)
    return c[np.argsort(d, kind="stable")[:10]]

def search(q, ef):
    hits = client.search(
        collection_name=name,
        data=[x[q].tolist()],
        anns_field="vector",
        filter=f"flight_group != {int(groups[q])}",
        limit=10,
        search_params={
            "metric_type": "L2",
            "params": {"ef": ef}
        }
    )[0]

    r = np.array([int(v["id"]) for v in hits], dtype=int)

    assert len(r) == 10
    assert np.all(groups[r] != groups[q])
    return r

methods = ["Exact", "LSH-2", "LSH-4", "LSH-8"] + [
    f"HNSW-{ef}" for ef in [16, 32, 64, 128]
]

records = []
neighbors = []

try:
    client.load_collection(name)
    print("Database:", db)
    print("Collection:", client.get_collection_stats(name))

    assert int(client.get_collection_stats(name)["row_count"]) == len(x)

    for q in queries[:3]:
        for ef in [16, 32, 64, 128]:
            search(q, ef)

    rng = np.random.default_rng(42)

    for q in queries:
        reference = rank(q, all_idx)

        for method in rng.permutation(methods):
            start = time.perf_counter()

            if method == "Exact":
                found = rank(q, all_idx)

            elif method.startswith("LSH"):
                k = int(method.split("-")[1])
                candidates = np.unique([
                    i for t in range(k)
                    for i in tables[t][h[q, t]]
                ]).astype(int)
                found = rank(q, candidates)

            else:
                ef = int(method.split("-")[1])
                found = search(q, ef)

            elapsed = (time.perf_counter() - start) * 1000

            recall = len(set(reference) & set(found)) / 10
            precision = y[found].sum() / 10

            records.append([
                method, ids[q], recall, precision, elapsed
            ])

            if method == "HNSW-64":
                for r, j in enumerate(found, 1):
                    neighbors.append([
                        ids[q], ids[j], flights[j], r,
                        float(np.sum((x[q]-x[j])**2)),
                        int(y[j])
                    ])

finally:
    client.close()

with open(out / "milvus_queries.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "method", "window_id", "recall_at_10",
        "precision_at_10", "latency_ms"
    ])
    w.writerows(records)

with open(out / "milvus_neighbors.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "query_window", "neighbor_window", "neighbor_flight",
        "rank", "distance_squared", "holding"
    ])
    w.writerows(neighbors)

summary = []

print()
print(f"{'Method':12} {'Recall@10':>10} {'P@10':>10} {'P50(ms)':>12} {'P95(ms)':>12}")

for method in methods:
    v = np.array([
        r[2:] for r in records if r[0] == method
    ], dtype=float)

    row = [
        method, v[:,0].mean(), v[:,1].mean(),
        np.percentile(v[:,2],50),
        np.percentile(v[:,2],95)
    ]

    summary.append(row)
    print(f"{row[0]:12}" + "".join(f"{z:12.4f}" for z in row[1:]))

with open(out / "milvus_benchmark.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "method", "recall_at_10", "precision_at_10",
        "p50_ms", "p95_ms"
    ])
    w.writerows(summary)

print("\nMILVUS_BENCHMARK_SUCCESS")
