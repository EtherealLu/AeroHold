# 在多机场验证集上比较不同近邻数、融合权重与触发范围，保存后续推理使用的配置。

import os
import sys
import csv
import json
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient
from model_config import threshold_bin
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

thresholds = json.loads((root / "thresholds.json").read_text(encoding="utf-8"))
base = thresholds["Balanced-RF"]
cut = threshold_bin(base["threshold"])
if cut != base["threshold_bin"]:
    raise ValueError("Balanced-RF threshold and threshold bin differ")
threshold = cut / 100
if LEGACY:
    assert cut == 42
complete = np.flatnonzero(val["complete"])

if LEGACY: assert len(x) == 199826
if LEGACY: assert len(y) == 75709
if LEGACY: assert len(complete) == 42765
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
        str(root / "multisource_hnsw.db")
    )

    ids = np.empty((len(complete), 15), dtype=np.int64)
    distances = np.empty((len(complete), 15), dtype=np.float64)

    start = time.perf_counter()

    try:
        client.load_collection("multisource_reference")

        for lo in range(0, len(complete), 64):
            hi = min(lo + 64, len(complete))
            queries = complete[lo:hi]

            results = client.search(
                collection_name="multisource_reference",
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

airports = ["EGLL", "EGLC", "EIDW"]
airport = val["airport"]

with (root / "validation_metrics.csv").open() as f:
    records = list(csv.DictReader(f))

for row in records:
    if row["model"] != "Balanced-RF":
        continue

    m = airport == row["airport"]

    assert np.sum(m & base_pred & (y == 1)) == int(row["TP"])
    assert np.sum(m & base_pred & (y == 0)) == int(row["FP"])
    assert np.sum(m & ~base_pred & (y == 1)) == int(row["FN"])

print("RF validation reproduction: PASS")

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

    per_airport = {}

    for a in airports:
        m = airport == a
        t = int(np.sum(m & pred & (y == 1)))
        f = int(np.sum(m & pred & (y == 0)))
        n = int(np.sum(m & ~pred & (y == 1)))

        per_airport["f1_" + a] = 2*t/max(2*t+f+n,1)

    macro = np.mean(list(per_airport.values()))

    return {
        "macro_f1": float(macro),
        **per_airport,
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
    "Balanced-RF", rf, base_pred, []
)

rows = [baseline]
best = {}

def register(row, scores, pred):
    rows.append(row)
    name = row["model"]

    key = (
        row["macro_f1"],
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
config["selection_metric"] = "source_airport_macro_f1"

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


print()
print(f"{'Model':20s} {'Queries':>8s} {'EGLL':>9s} "
      f"{'EGLC':>9s} {'EIDW':>9s} {'Macro F1':>10s}")

for r in summary:
    print(f"{r['model']:20s} {r['queries']:8d} "
          f"{r['f1_EGLL']:9.6f} {r['f1_EGLC']:9.6f} "
          f"{r['f1_EIDW']:9.6f} {r['macro_f1']:10.6f}")
