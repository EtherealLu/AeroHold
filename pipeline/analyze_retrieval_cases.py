# 对照随机森林和近邻复核后的判定，保留具体案例及其参考窗口，便于追踪改判依据。

import numpy as np
import pandas as pd
from pathlib import Path

p = Path("outputs/final-predict-20261129T145903Z")
r = Path("outputs/retrieval-egll-20261129T143237Z")

d = dict(np.load(p / "egll_test_final_predictions.npz"))
ref = dict(np.load(r / "reference_vectors.npz"))

a = d["active_index"]
ids = d["neighbor_ids"]
dist = d["neighbor_d2"]
labels = ref["label"][ids]

y = d["label"][a].astype(bool)
rf = d["rf_prediction"][a].astype(bool)
pred = d["final_prediction"][a].astype(bool)

mixed = (labels.sum(axis=1) > 0) & (labels.sum(axis=1) < labels.shape[1])

groups = {
    "Recovered FN": y & ~rf & pred,
    "Corrected FP": ~y & rf & ~pred,
    "New FP": ~y & ~rf & pred,
    "New FN": y & rf & ~pred
}

records = []
neighbors = []

for name, mask in groups.items():
    candidates = np.flatnonzero(mask & mixed)

    print(name, "total:", mask.sum(),
          "mixed neighbors:", len(candidates))

    if not len(candidates):
        continue

    gain = d["final_score"][a[candidates]] - d["rf_score"][a[candidates]]
    j = candidates[np.argsort(gain)[len(candidates)//2]]
    q = a[j]

    w = np.exp(-(dist[j]-dist[j,0]) /
               (2*max(np.median(dist[j]),1e-8)))
    w /= w.sum()

    knn = np.dot(w, labels[j])
    uniform = labels[j].mean()
    fusion = .25*d["rf_score"][q]+.75*knn

    assert np.isclose(fusion, d["final_score"][q])

    records.append({
        "type": name,
        "flight": d["flight"][q],
        "window": d["window_id"][q],
        "label": int(y[j]),
        "rf": d["rf_score"][q],
        "positive_neighbors": int(labels[j].sum()),
        "uniform": uniform,
        "weighted": knn,
        "fusion": fusion
    })

    for k,n in enumerate(ids[j]):
        neighbors.append({
            "type": name,
            "query": d["window_id"][q],
            "rank": k+1,
            "flight": ref["flight"][n],
            "window": ref["window_id"][n],
            "label": labels[j,k],
            "distance_squared": dist[j,k],
            "weight": w[k]
        })

df = pd.DataFrame(records)
df.to_csv(p / "case_comparison.csv", index=False)
pd.DataFrame(neighbors).to_csv(
    p / "case_neighbors.csv", index=False
)

print()
print(df.drop(columns=["window"]).round(4).to_string(index=False))
