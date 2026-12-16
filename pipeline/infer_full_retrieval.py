# 在全量窗口上应用验证阶段选定的复核策略，输出事件统计所需的最终预测。

import sys
import json
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient

root = Path(sys.argv[1])
refroot = Path("outputs/retrieval-egll-20261129T143237Z")

ref = dict(np.load(refroot / "reference_vectors.npz"))
data = dict(np.load(root / "full_vectors.npz"))

config = json.loads(
    (refroot / "adaptive_config.json").read_text()
)

k = int(config["k"])
alpha = float(config["alpha"])
radius = float(config["radius"])

assert (k, alpha, radius) == (15, 0.75, 0.30)

x = ref["vectors"]
v = data["vectors"]
rf = data["score"]
flights = ref["flight"]
labels = ref["label"]
query_flights = data["flight"]

assert len(x) == 119062
assert len(v) == 357920

active = np.flatnonzero(
    data["complete"]
    & (np.abs(rf-0.46) <= radius)
)

base_pred = np.floor(rf*100) >= 46
final_score = rf.copy()

neighbor_ids = np.empty(
    (len(active), k), dtype=np.int64
)

neighbor_d2 = np.empty(
    (len(active), k), dtype=np.float64
)

excluded_self = 0

print("Total windows:", len(v))
print("Triggered queries:", len(active))
print("Trigger rate:", len(active)/len(v), flush=True)

client = MilvusClient(
    str(refroot / "egll_retrieval_hnsw.db")
)

try:
    client.load_collection("egll_reference")
    start = time.perf_counter()

    for lo in range(0, len(active), 64):
        hi = min(lo+64, len(active))
        queries = active[lo:hi]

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

            keep = flights[candidates] != query_flights[q]
            excluded_self += int((~keep).sum())
            candidates = candidates[keep]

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

            assert query_flights[q] not in flights[ids]
            assert len(set(flights[ids])) == k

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

        if lo % 2048 == 0 or hi == len(active):
            print(
                f"Retrieved: {hi}/{len(active)}",
                flush=True
            )

    elapsed = time.perf_counter()-start

finally:
    client.close()

final_pred = np.floor(final_score*100) >= 46

assert np.isfinite(final_score).all()

np.savez_compressed(
    root / "full_final_predictions.npz",
    **{
        c: data[c] for c in [
            "airport", "flight", "window_id",
            "base_lo", "base_hi", "split", "label"
        ]
    },
    rf_score=rf,
    final_score=final_score,
    rf_prediction=base_pred.astype(np.int8),
    final_prediction=final_pred.astype(np.int8),
    active_index=active,
    neighbor_ids=neighbor_ids,
    neighbor_d2=neighbor_d2
)

print("Retrieval seconds:", round(elapsed, 3))
print("Excluded same-flight candidates:", excluded_self)
print("RF positive windows:", base_pred.sum())
print("Final positive windows:", final_pred.sum())
print("Changed decisions:", np.sum(base_pred != final_pred))
print("FULL_RETRIEVAL_INFERENCE_SUCCESS")
