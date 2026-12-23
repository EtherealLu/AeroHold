# 用同一份验证近邻缓存搜索触发半径、近邻数和融合权重，避免为每组参数重建索引。

import os
import sys
import csv
import json
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient
from model_config import validation_threshold
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])
ref = np.load(root / "reference_vectors.npz")
val = np.load(root / "validation_vectors.npz")

x = ref["vectors"]
v = val["vectors"]
flights = ref["flight"]
labels = ref["label"]
y = val["label"]
rf = val["score"].astype(np.float64)

cut = validation_threshold("ADSB_RF_RUN", "RF-Multi", 46)
threshold = cut / 100
complete = np.flatnonzero(val["complete"])

if LEGACY: assert len(x) == 119062
if LEGACY: assert len(y) == 53596
if LEGACY: assert len(complete) == 32375
assert not set(flights) & set(val["flight"])

cache = root / "neighbor_cache.npz"

if cache.exists():
    data = np.load(cache)
    assert np.array_equal(data["queries"], complete)
    ids = data["ids"]
    distances = data["distances"]
    print("Neighbor cache loaded")
else:
    client = MilvusClient(
        str(root / "egll_retrieval_hnsw.db")
    )

    ids = np.empty((len(complete), 15), dtype=np.int64)
    distances = np.empty((len(complete), 15), dtype=np.float64)

    start = time.perf_counter()

    try:
        client.load_collection("egll_reference")

        for lo in range(0, len(complete), 64):
            hi = min(lo + 64, len(complete))
            queries = complete[lo:hi]

            results = client.search(
                collection_name="egll_reference",
                data=v[queries].tolist(),
                limit=128,
                search_params={
                    "metric_type": "L2",
                    "params": {"ef": 256}
                }
            )

            assert len(results) == len(queries)

            for j, hits in enumerate(results):
                q = queries[j]
                candidates = np.array(
                    [int(h["id"]) for h in hits],
                    dtype=np.int64
                )

                assert len(candidates) == 128
                assert candidates.min() >= 0
                assert candidates.max() < len(x)

                d2 = np.sum(
                    (x[candidates] - v[q]) ** 2,
                    axis=1
                )

                # 对近似召回的候选按真实平方距离重排，以行号打破平局。一个航班只保留最近窗口。
                order = np.lexsort((candidates, d2))
                seen = set()
                selected = []

                for p in order:
                    idx = candidates[p]
                    flight = flights[idx]

                    if flight in seen:
                        continue

                    seen.add(flight)
                    selected.append(p)

                    if len(selected) == 15:
                        break

                assert len(selected) == 15

                ids[lo+j] = candidates[selected]
                distances[lo+j] = d2[selected]

            if lo % 2048 == 0 or hi == len(complete):
                print(
                    f"Retrieved: {hi}/{len(complete)}",
                    flush=True
                )

        elapsed = time.perf_counter() - start

        print("Retrieval seconds:", round(elapsed, 3))
        print("Queries per second:",
              round(len(complete) / elapsed, 3))

    finally:
        client.close()

    np.savez_compressed(
        root / "neighbor_cache.tmp.npz",
        queries=complete,
        ids=ids,
        distances=distances
    )

    (root / "neighbor_cache.tmp.npz").replace(cache)

assert ids.shape == (len(complete), 15)
assert distances.shape == ids.shape
assert np.isfinite(distances).all()

base_pred = np.floor(rf * 100) >= cut

if LEGACY: assert int(np.sum(base_pred & (y == 1))) == 5917
if LEGACY: assert int(np.sum(base_pred & (y == 0))) == 1016

def average_precision(scores):
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    yy = y[order]

    end = np.r_[
        np.flatnonzero(s[:-1] != s[1:]),
        len(s)-1
    ]

    tp = np.cumsum(yy)[end]
    precision = tp / (end+1)
    recall = tp / y.sum()

    return float(
        np.sum(np.diff(np.r_[0.0, recall]) * precision)
    )

def evaluate(name, scores, pred, active,
             k=0, alpha=0, radius=0):

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    p = tp / max(tp+fp, 1)
    r = tp / max(tp+fn, 1)

    return {
        "model": name,
        "k": k,
        "alpha": alpha,
        "radius": radius,
        "queries": int(len(active)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": p,
        "recall": r,
        "f1": 2*p*r/max(p+r, 1e-12),
        "AP": average_precision(scores),
        "corrected_FP": int(np.sum(
            base_pred & ~pred & (y == 0)
        )),
        "recovered_FN": int(np.sum(
            ~base_pred & pred & (y == 1)
        )),
        "new_FP": int(np.sum(
            ~base_pred & pred & (y == 0)
        )),
        "new_FN": int(np.sum(
            base_pred & ~pred & (y == 1)
        ))
    }

baseline = evaluate(
    "RF-Multi", rf, base_pred, []
)

rows = [baseline]
best = {}

def register(row, scores, pred):
    rows.append(row)
    name = row["model"]

    key = (
        row["f1"],
        -row["queries"],
        row["precision"]
    )

    if name not in best or key > best[name][0]:
        best[name] = (
            key, row, scores.copy(), pred.copy()
        )

for k in [5, 10, 15]:
    d = distances[:, :k]
    sigma2 = np.maximum(np.median(d, axis=1), 1e-8)

    weights = np.exp(
        -(d-d[:, :1]) / (2*sigma2[:, None])
    )

    knn = np.sum(
        weights * labels[ids[:, :k]], axis=1
    ) / weights.sum(axis=1)

    scores = rf.copy()
    scores[complete] = knn

    pred = base_pred.copy()
    pred[complete] = knn >= 0.5

    register(
        evaluate(
            "KNN-Fallback", scores, pred,
            complete, k, 1.0, 1.0
        ),
        scores, pred
    )

    for alpha in [0.25, 0.5, 0.75]:
        # 半径决定哪些完整窗口需要复核。半径为 1 时覆盖所有完整窗口，用作检索成本对照。
        for radius in [0.05, 0.10, 0.20, 0.30, 1.0]:

            mask = np.abs(
                rf[complete]-threshold
            ) <= radius

            active = complete[mask]

            scores = rf.copy()
            scores[active] = (
                (1-alpha)*rf[active]
                + alpha*knn[mask]
            )

            pred = base_pred.copy()
            pred[active] = (
                np.floor(scores[active]*100) >= cut
            )

            name = (
                "RF-KNN-All" if radius == 1.0
                else "RF-KNN-Adaptive"
            )

            register(
                evaluate(
                    name, scores, pred,
                    active, k, alpha, radius
                ),
                scores, pred
            )

summary = [baseline] + [
    best[n][1] for n in [
        "KNN-Fallback",
        "RF-KNN-All",
        "RF-KNN-Adaptive"
    ]
]

for filename, records in [
    ("retrieval_grid.csv", rows),
    ("retrieval_summary.csv", summary)
]:
    with open(root / filename, "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

print()
print(f"{'Model':20s} {'Queries':>8s} "
      f"{'Precision':>10s} {'Recall':>9s} "
      f"{'F1':>9s} {'AP':>9s}")

for r in summary:
    print(
        f"{r['model']:20s} "
        f"{r['queries']:8d} "
        f"{r['precision']:10.6f} "
        f"{r['recall']:9.6f} "
        f"{r['f1']:9.6f} "
        f"{r['AP']:9.6f}"
    )

print()
print("ERROR CORRECTION")

for r in summary:
    print(
        r["model"],
        "Corrected FP:", r["corrected_FP"],
        "Recovered FN:", r["recovered_FN"],
        "New FP:", r["new_FP"],
        "New FN:", r["new_FN"]
    )

_, config, scores, pred = best["RF-KNN-Adaptive"]
config["threshold"] = threshold

with open(root / "adaptive_config.json", "w") as f:
    json.dump(config, f, indent=2)

np.savez_compressed(
    root / "adaptive_validation.npz",
    window_id=val["window_id"],
    label=y,
    rf_score=rf,
    final_score=scores,
    prediction=pred.astype(np.int8)
)

print()
print("BEST ADAPTIVE CONFIGURATION")
print("K:", config["k"])
print("Alpha:", config["alpha"])
print("Uncertainty radius:", config["radius"])
print("Triggered queries:", config["queries"])
print("Trigger rate:",
      round(config["queries"]/len(y), 6))
print("RETRIEVAL_ENHANCED_VALIDATION_SUCCESS")
