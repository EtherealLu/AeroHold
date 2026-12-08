import sys
import csv
import json
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient

root = Path(sys.argv[1])
refroot = Path("outputs/retrieval-egll-20261129T143237Z")

ref = np.load(refroot / "reference_vectors.npz")
x = ref["vectors"]
labels = ref["label"]
flights = ref["flight"]

config = json.loads(
    (refroot / "adaptive_config.json").read_text()
)

k = int(config["k"])
alpha = float(config["alpha"])
radius = float(config["radius"])

assert k == 15
assert alpha == 0.75
assert radius == 0.30

threshold = 0.46

def average_precision(y, scores):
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

def evaluate(dataset, name, y, pred, scores=None):
    pred = pred.astype(bool)

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    p = tp / max(tp+fp, 1)
    r = tp / max(tp+fn, 1)
    f1 = 2*p*r/max(p+r, 1e-12)

    return {
        "dataset": dataset,
        "model": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "AP": average_precision(y, scores)
              if scores is not None else None
    }

client = MilvusClient(
    str(refroot / "egll_retrieval_hnsw.db")
)

results = []
runtime = []

try:
    client.load_collection("egll_reference")

    for name in ["egll_test", "eglc_transfer"]:
        data = np.load(root / f"{name}_vectors.npz")

        v = data["vectors"]
        y = data["label"]
        rf = data["score"]

        if name == "egll_test":
            assert not set(flights) & set(data["flight"])

        active = np.flatnonzero(
            data["complete"]
            & (np.abs(rf-threshold) <= radius)
        )

        base_pred = np.floor(rf*100) >= 46
        final_score = rf.copy()
        final_pred = base_pred.copy()

        neighbor_ids = np.empty(
            (len(active), k), dtype=np.int64
        )

        neighbor_d2 = np.empty(
            (len(active), k), dtype=np.float64
        )

        start = time.perf_counter()

        for lo in range(0, len(active), 64):
            hi = min(lo+64, len(active))
            queries = active[lo:hi]

            hits_batch = client.search(
                collection_name="egll_reference",
                data=v[queries].tolist(),
                limit=128,
                search_params={
                    "metric_type": "L2",
                    "params": {"ef": 256}
                }
            )

            assert len(hits_batch) == len(queries)

            for j, hits in enumerate(hits_batch):
                q = queries[j]

                candidates = np.array(
                    [int(h["id"]) for h in hits],
                    dtype=np.int64
                )

                d2 = np.sum(
                    (x[candidates]-v[q])**2,
                    axis=1
                )

                order = np.lexsort((candidates, d2))
                seen = set()
                selected = []

                for pos in order:
                    idx = candidates[pos]
                    flight = flights[idx]

                    if flight in seen:
                        continue

                    seen.add(flight)
                    selected.append(pos)

                    if len(selected) == k:
                        break

                assert len(selected) == k

                ids = candidates[selected]
                d = d2[selected].astype(np.float64)

                neighbor_ids[lo+j] = ids
                neighbor_d2[lo+j] = d

                sigma2 = max(np.median(d), 1e-8)
                weights = np.exp(
                    -(d-d[0])/(2*sigma2)
                )

                knn = np.sum(
                    weights*labels[ids]
                ) / weights.sum()

                final_score[q] = (
                    (1-alpha)*rf[q] + alpha*knn
                )

        final_pred[active] = (
            np.floor(final_score[active]*100) >= 46
        )

        elapsed = time.perf_counter()-start

        runtime.append({
            "dataset": name,
            "windows": len(y),
            "queries": len(active),
            "trigger_rate": len(active)/len(y),
            "retrieval_seconds": elapsed
        })

        predictions = {
            "Rule": data["rule_prediction"].astype(bool)
        }

        scores = {}

        for model, col, cut in [
            ("LR-Base", "lr_base_score", 43),
            ("LR-Multi", "lr_multi_score", 39),
            ("Quality-Context", "quality_score", 39),
            ("Quality-HNM-4", "hnm_score", 24),
            ("RF-Multi", "score", 46)
        ]:
            scores[model] = data[col]
            predictions[model] = (
                np.floor(data[col]*100) >= cut
            )

        scores["RF-KNN-Adaptive"] = final_score
        predictions["RF-KNN-Adaptive"] = final_pred

        print()
        print(name, flush=True)
        print(f"{'Model':20s} {'P':>9s} {'R':>9s} "
              f"{'F1':>9s} {'AP':>9s}")

        for model, pred in predictions.items():
            row = evaluate(
                name, model, y, pred, scores.get(model)
            )

            results.append(row)

            ap = "-" if row["AP"] is None else f"{row['AP']:.6f}"

            print(
                f"{model:20s} "
                f"{row['precision']:9.6f} "
                f"{row['recall']:9.6f} "
                f"{row['f1']:9.6f} {ap:>9s}"
            )

        print("Triggered queries:", len(active))
        print("Trigger rate:", round(len(active)/len(y), 6))
        print("Retrieval seconds:", round(elapsed, 3))

        print("Corrected FP:", np.sum(base_pred & ~final_pred & (y==0)))
        print("Recovered FN:", np.sum(~base_pred & final_pred & (y==1)))
        print("New FP:", np.sum(~base_pred & final_pred & (y==0)))
        print("New FN:", np.sum(base_pred & ~final_pred & (y==1)))

        np.savez_compressed(
            root / f"{name}_final_predictions.npz",
            window_id=data["window_id"],
            flight=data["flight"],
            airport=data["airport"],
            base_lo=data["base_lo"],
            base_hi=data["base_hi"],
            label=y,
            rf_score=rf,
            final_score=final_score,
            rf_prediction=base_pred.astype(np.int8),
            final_prediction=final_pred.astype(np.int8),
            active_index=active,
            neighbor_ids=neighbor_ids,
            neighbor_d2=neighbor_d2,
            **{
                "prediction_" + n.replace("-", "_"):
                p.astype(np.int8)
                for n,p in predictions.items()
            }
        )

    for filename, rows in [
        ("final_metrics.csv", results),
        ("retrieval_runtime.csv", runtime)
    ]:
        with open(root / filename, "w") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

    print("FINAL_EVALUATION_SUCCESS")

finally:
    client.close()
