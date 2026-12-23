# 在相同测试窗口上切换近邻复核策略，分开衡量分类收益和调用检索的成本。

import json
import csv
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient

p = Path("outputs/final-predict-20261129T145903Z")
r = Path("outputs/retrieval-egll-20261129T143237Z")

v = np.load(p / "egll_test_vectors.npz")
d = np.load(p / "egll_test_final_predictions.npz")
ref = np.load(r / "reference_vectors.npz")
cfg = json.loads((r / "adaptive_config.json").read_text())

x = ref["vectors"]
labels = ref["label"]
flights = ref["flight"]
vectors = v["vectors"]

y = d["label"].astype(bool)
rf = d["rf_score"]
complete = np.flatnonzero(v["complete"])
active = d["active_index"]

k = int(cfg["k"])
alpha = cfg["alpha"]
radius = cfg["radius"]
threshold = 0.46

assert np.array_equal(v["window_id"], d["window_id"])
assert np.array_equal(v["label"], d["label"])
assert not set(flights) & set(d["flight"])
assert np.array_equal(
    active,
    np.flatnonzero(v["complete"] & (np.abs(rf-threshold)<=radius))
)

weighted = np.full(len(y), np.nan)
uniform = np.full(len(y), np.nan)

client = MilvusClient(str(r / "egll_retrieval_hnsw.db"))

try:
    client.load_collection("egll_reference")

    for i in range(0, len(complete), 64):
        queries = complete[i:i+64]

        results = client.search(
            collection_name="egll_reference",
            data=vectors[queries].tolist(),
            limit=128,
            search_params={
                "metric_type": "L2",
                "params": {"ef": 256}
            }
        )

        for q, hits in zip(queries, results):
            ids = np.array([int(h["id"]) for h in hits])
            dist = np.sum((x[ids]-vectors[q])**2, axis=1)

            seen = set()
            selected = []

            for j in np.lexsort((ids, dist)):
                f = flights[ids[j]]
                if f in seen:
                    continue
                seen.add(f)
                selected.append(j)
                if len(selected) == k:
                    break

            assert len(selected) == k

            ids = ids[selected]
            dist = dist[selected].astype(float)
            w = np.exp(
                -(dist-dist[0])/(2*max(np.median(dist),1e-8))
            )

            weighted[q] = np.dot(w,labels[ids])/w.sum()
            uniform[q] = labels[ids].mean()

        if (i//64)%100 == 0:
            print(f"Retrieved: {min(i+64,len(complete))}/{len(complete)}",
                  flush=True)

finally:
    client.close()

def classify(score):
    return np.floor(score*100) >= 46

def fuse(indices, votes):
    score = rf.copy()
    score[indices] = (
        (1-alpha)*rf[indices]+alpha*votes[indices]
    )
    return score

def metrics(pred):
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())

    return [
        tp, fp, fn, tn,
        tp/max(tp+fp,1),
        tp/max(tp+fn,1),
        2*tp/max(2*tp+fp+fn,1)
    ]

assert np.isfinite(weighted[complete]).all()

adaptive = fuse(active, weighted)
saved = d["final_score"]

print("Fusion replay max error:",
      np.max(np.abs(adaptive-saved)))

assert np.allclose(adaptive,saved,rtol=1e-6,atol=1e-7)
assert np.array_equal(
    classify(adaptive),d["final_prediction"]
)

knn = rf.copy()
knn[complete] = weighted[complete]

methods = [
    ("RF",0,rf),
    ("KNN-Fallback",len(complete),knn),
    ("Full-Fusion",len(complete),fuse(complete,weighted)),
    ("Adaptive-Uniform",len(active),fuse(active,uniform)),
    ("Adaptive-Weighted",len(active),saved)
]

rows = [
    [name,n,*metrics(classify(score))]
    for name,n,score in methods
]

rng = np.random.default_rng(42)
random_rows = []

for i in range(200):
    idx = rng.choice(complete,len(active),replace=False)
    m = metrics(classify(fuse(idx,weighted)))
    random_rows.append([i,*m])

header = ["TP","FP","FN","TN","precision","recall","f1"]

with (p / "retrieval_ablation.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["method","queries",*header])
    writer.writerows(rows)

with (p / "random_budget.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["repeat",*header])
    writer.writerows(random_rows)

np.savez_compressed(
    p / "test_retrieval_votes.npz",
    window_id=d["window_id"],
    weighted=weighted,
    uniform=uniform,
    complete=complete,
    active=active
)

print()
print("Test windows:",len(y))
print("Complete windows:",len(complete))
print("Adaptive queries:",len(active))
print("Reference vectors:",len(x))
print()

print(f"{'Method':<22}{'Queries':>8}{'Precision':>12}"
      f"{'Recall':>12}{'F1':>12}")

for name,n,tp,fp,fn,tn,pr,rc,f1 in rows:
    print(f"{name:<22}{n:8d}{pr:12.6f}{rc:12.6f}{f1:12.6f}")

random_f1 = np.array([row[-1] for row in random_rows])

print()
print("Random budget repetitions:",len(random_f1))
print("Random F1 mean:",round(random_f1.mean(),6))
print("Random F1 std:",round(random_f1.std(),6))
print("Random F1 2.5%-97.5%:",
      np.quantile(random_f1,[.025,.975]))
print("Adaptive F1:",round(rows[-1][-1],6))
print("Adaptive minus random mean (pp):",
      round(100*(rows[-1][-1]-random_f1.mean()),4))
