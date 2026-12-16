# 根据预测文件中的近邻编号回查参考窗口，导出单个决策所用的案例证据。

import numpy as np
import pandas as pd
from pathlib import Path

p = Path("outputs/final-predict-20261129T145903Z")
r = Path("outputs/retrieval-egll-20261129T143237Z")

d = np.load(p / "egll_test_final_predictions.npz")
ref = np.load(r / "reference_vectors.npz")

a = d["active_index"]
rf = d["rf_score"]
final = d["final_score"]

mask = (d["label"][a] == 1) & (d["rf_prediction"][a] == 0) & (d["final_prediction"][a] == 1)

j = np.flatnonzero(mask)
j = j[np.argmax(final[a[j]] - rf[a[j]])]
q = a[j]

ids = d["neighbor_ids"][j]
dist = d["neighbor_d2"][j]
labels = ref["label"][ids]

w = np.exp(-(dist-dist[0]) / (2*max(np.median(dist), 1e-8)))
w /= w.sum()

knn = np.sum(w*labels)
fusion = 0.25*rf[q] + 0.75*knn

assert len(set(ref["flight"][ids])) == 15
assert not set(ref["flight"]) & set(d["flight"])
assert np.isclose(fusion, final[q], rtol=1e-8, atol=1e-8)

df = pd.DataFrame({
    "rank": np.arange(1,16),
    "flight": ref["flight"][ids],
    "window": ref["window_id"][ids],
    "label": labels,
    "distance_squared": dist,
    "weight": w
})

df.insert(0, "query_window", d["window_id"][q])
df.to_csv(p / "retrieval_case.csv", index=False)

print("Flight:", d["flight"][q])
print("Window:", d["window_id"][q])
print("Reference label:", d["label"][q])
print("RF:", round(rf[q],6))
print("KNN:", round(knn,6))
print("Fusion:", round(fusion,6))
print("Threshold: 0.46")
print(df.drop(columns=["query_window","window"]).round(6).to_string(index=False))
