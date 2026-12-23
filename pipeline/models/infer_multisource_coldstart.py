# 读取源机场确定的分类阈值和检索参数，对留出机场执行推理，预测阶段不使用目标标签。

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient
from model_config import retrieval_parameters, threshold_bin

p = Path(sys.argv[1])

d = dict(np.load(p / "coldstart_vectors.npz"))
ref = dict(np.load(p / "reference_vectors.npz"))

cfg = json.loads((p / "adaptive_config.json").read_text())
thresholds = json.loads((p / "thresholds.json").read_text())

k, alpha, radius = retrieval_parameters(cfg)
balanced = thresholds["Balanced-RF"]
cut = threshold_bin(balanced["threshold"])
if cut != balanced["threshold_bin"] or cut != threshold_bin(cfg["threshold"]):
    raise ValueError("Retrieval configuration and Balanced-RF validation thresholds differ")
threshold = cut / 100
if os.environ.get("ADSB_LEGACY_CHECKS") == "1":
    assert (k, alpha, radius, cut) == (5, .5, .3, 42)
assert not set(d["flight"]) & set(ref["flight"])
assert not np.any(ref["airport"] == "LFPG")
assert np.all(d["label"][d["airport"] == "LFPG"] == -1)

rf = d["balanced_score"]
x = ref["vectors"]
labels = ref["label"]
flights = ref["flight"]
vectors = d["vectors"]

active = np.flatnonzero(
    d["complete"] & (np.abs(rf-threshold) <= radius)
)

final = rf.copy()
neighbor_ids = np.empty((len(active), k), dtype=np.int64)
neighbor_d2 = np.empty((len(active), k), dtype=float)

client = MilvusClient(str(p / "multisource_hnsw.db"))
start = time.perf_counter()

try:
    client.load_collection("multisource_reference")

    for lo in range(0, len(active), 64):
        queries = active[lo:lo+64]

        results = client.search(
            collection_name="multisource_reference",
            data=vectors[queries].tolist(),
            limit=128,
            search_params={
                "metric_type": "L2",
                "params": {"ef": 256}
            }
        )

        assert len(results) == len(queries)

        for i, (q, hits) in enumerate(zip(queries, results)):
            ids = np.array([int(h["id"]) for h in hits])
            dist = np.sum((x[ids]-vectors[q])**2, axis=1)

            selected = []
            seen = set()

            for j in np.lexsort((ids, dist)):
                f = flights[ids[j]]

                if f == d["flight"][q] or f in seen:
                    continue

                selected.append(j)
                seen.add(f)

                if len(selected) == k:
                    break

            assert len(selected) == k

            ids = ids[selected]
            dist = dist[selected].astype(float)

            w = np.exp(
                -(dist-dist[0]) /
                (2*max(np.median(dist), 1e-8))
            )

            vote = np.dot(w, labels[ids])/w.sum()

            final[q] = (1-alpha)*rf[q] + alpha*vote

            neighbor_ids[lo+i] = ids
            neighbor_d2[lo+i] = dist

        if (lo//64) % 100 == 0:
            print("Retrieved:", min(lo+64,len(active)),
                  "/",len(active),flush=True)

finally:
    client.close()

elapsed = time.perf_counter()-start

def classify(score, cut):
    return np.floor(score*100) >= cut

methods = [
    "Original-RF", "Single-RF", "Multi-RF",
    "Balanced-RF", "Balanced-RF-KNN"
]

scores = np.column_stack([
    d["single_score"],
    d["single_score"],
    d["multi_score"],
    rf,
    final
])

cuts = [
    46,
    thresholds["Single-RF"]["threshold_bin"],
    thresholds["Multi-RF"]["threshold_bin"],
    thresholds["Balanced-RF"]["threshold_bin"],
    thresholds["Balanced-RF"]["threshold_bin"]
]

pred = np.column_stack([
    classify(scores[:,i],cut)
    for i,cut in enumerate(cuts)
])

fields = [
    "airport", "flight", "window_id",
    "base_lo", "base_hi", "label", "complete"
]

np.savez_compressed(
    p / "coldstart_predictions.npz",
    **{c:d[c] for c in fields},
    methods=np.array(methods),
    scores=scores,
    predictions=pred,
    active_index=active,
    neighbor_ids=neighbor_ids,
    neighbor_d2=neighbor_d2
)

print()
print(f"{'Airport':8s}{'Windows':>10s}"
      f"{'Queries':>10s}{'Rate':>10s}")

for a in ["EGLL","EGLC","EIDW","LFPG"]:
    n = int((d["airport"] == a).sum())
    q = int((d["airport"][active] == a).sum())

    print(f"{a:8s}{n:10d}{q:10d}{q/n:10.4%}")

print("Retrieval seconds:",round(elapsed,3))
print("Total queries:",len(active))
print("Target labels accessed: No")
print("Frozen predictions saved")
