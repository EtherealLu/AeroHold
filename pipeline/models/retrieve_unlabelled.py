# 对阿姆斯特丹的无标签窗口做近邻复核，将连续命中整理为可回放的候选事件。

import sys
import csv
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from pymilvus import MilvusClient

p = Path(sys.argv[1])
r = Path("outputs/retrieval-egll-20261129T143237Z")

ref = np.load(r / "reference_vectors.npz")
data = np.load(p / "vectors.npz")
cfg = json.loads((r / "adaptive_config.json").read_text())

k = int(cfg["k"])
alpha = float(cfg["alpha"])
radius = float(cfg["radius"])
threshold = 0.46

x = ref["vectors"]
v = data["vectors"]
rf = data["score"]
score = rf.copy()
base = data["rf_prediction"].astype(bool)

active = np.flatnonzero(
    data["complete"] & (np.abs(rf-threshold) <= radius)
)

ids_all = np.empty((len(active), k), dtype=np.int64)
d_all = np.empty((len(active), k), dtype=np.float64)

client = MilvusClient(str(r / "egll_retrieval_hnsw.db"))

try:
    client.load_collection("egll_reference")

    for lo in range(0, len(active), 64):
        queries = active[lo:lo+64]

        results = client.search(
            collection_name="egll_reference",
            data=v[queries].tolist(),
            limit=128,
            search_params={
                "metric_type": "L2",
                "params": {"ef": 256}
            }
        )

        for j, hits in enumerate(results):
            q = queries[j]
            ids = np.array([int(h["id"]) for h in hits])
            d = np.sum((x[ids]-v[q])**2, axis=1)

            seen = set()
            chosen = []

            for pos in np.lexsort((ids, d)):
                f = ref["flight"][ids[pos]]

                if f in seen:
                    continue

                seen.add(f)
                chosen.append(pos)

                if len(chosen) == k:
                    break

            assert len(chosen) == k

            ids = ids[chosen]
            d = d[chosen].astype(np.float64)

            sigma2 = max(np.median(d), 1e-8)
            w = np.exp(-(d-d[0])/(2*sigma2))
            knn = np.sum(w*ref["label"][ids])/w.sum()

            score[q] = (1-alpha)*rf[q] + alpha*knn
            ids_all[lo+j] = ids
            d_all[lo+j] = d

finally:
    client.close()

final = np.floor(score*100) >= 46

np.savez_compressed(
    p / "final_predictions.npz",
    window_id=data["window_id"],
    flight=data["flight"],
    base_lo=data["base_lo"],
    base_hi=data["base_hi"],
    rf_score=rf,
    final_score=score,
    rf_prediction=base,
    final_prediction=final,
    active_index=active,
    neighbor_ids=ids_all,
    neighbor_d2=d_all
)

def utc(t):
    return datetime.fromtimestamp(
        int(t), timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S")

def events(pred, scores, method):
    groups = defaultdict(list)

    for i in np.flatnonzero(pred):
        groups[data["flight"][i]].append(
            (int(data["base_lo"][i]),
             int(data["base_hi"][i])+1, i)
        )

    rows = []

    for flight, intervals in sorted(groups.items()):
        merged = []

        for lo, hi, i in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
                merged[-1][2].append(i)
            else:
                merged.append([lo, hi, [i]])

        for lo, hi, members in merged:
            rows.append({
                "method": method,
                "flight": flight,
                "start_s": lo,
                "end_s_exclusive": hi,
                "start_utc": utc(lo),
                "end_utc": utc(hi),
                "duration_min": (hi-lo)/60,
                "windows": len(members),
                "mean_score": float(scores[members].mean())
            })

    return rows

a = events(base, rf, "RF-Multi")
b = events(final, score, "RF-KNN-Adaptive")

fields = [
    "method", "flight", "start_s", "end_s_exclusive",
    "start_utc", "end_utc", "duration_min",
    "windows", "mean_score"
]

with open(p / "candidate_events.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(a+b)

print("Airport: EHAM")
print("Windows:", len(v))
print("Retrieval queries:", len(active))
print("Trigger rate:", round(len(active)/len(v), 6))
print("RF positive windows:", base.sum())
print("Final positive windows:", final.sum())
print("Negative to positive:", (~base & final).sum())
print("Positive to negative:", (base & ~final).sum())

for name, rows in [("RF-Multi", a), ("RF-KNN-Adaptive", b)]:
    print(name,
          "Events:", len(rows),
          "Flights:", len({r["flight"] for r in rows}),
          "Estimated hours:",
          round(sum(r["duration_min"] for r in rows)/60, 4))

print("\nCandidate events:")
for row in sorted(
    b, key=lambda r: -r["duration_min"]
)[:10]:
    print(row["flight"], row["start_utc"],
          round(row["duration_min"], 2), "min",
          "Score:", round(row["mean_score"], 4))

print("EHAM_UNLABELLED_MINING_SUCCESS")
