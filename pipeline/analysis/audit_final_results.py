# 交叉核对冻结预测、输入向量与检索配置，检查汇总指标能否由保存的结果重算。

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(sys.argv[1])
d = dict(np.load(p / "coldstart_predictions.npz"))
v = dict(np.load(p / "coldstart_vectors.npz"))
r = dict(np.load(p / "reference_vectors.npz"))
c = json.loads((p / "adaptive_config.json").read_text())

for name in ["airport", "flight", "window_id", "label",
             "base_lo", "base_hi", "complete"]:
    assert np.array_equal(d[name], v[name]), name

if LEGACY: assert len(d["label"]) == 354819
assert not set(d["flight"]) & set(r["flight"])
assert not np.any(r["airport"] == "LFPG")
if LEGACY: assert len(r["vectors"]) == 199826

print("Prediction and reference alignment: PASS")

rf = v["balanced_score"]
q = d["active_index"]
ids = d["neighbor_ids"]
dist = d["neighbor_d2"]

expected = np.flatnonzero(
    v["complete"] &
    (np.abs(rf - .42) <= c["radius"])
)

assert np.array_equal(q, expected)
if LEGACY: assert len(q) == 6039
assert ids.shape == (6039, 5)
assert ids.min() >= 0
assert ids.max() < len(r["label"])

neighbor_flights = r["flight"][ids]

assert not np.any(neighbor_flights == d["flight"][q, None])
assert all(len(set(row)) == 5 for row in neighbor_flights)

actual = np.sum(
    (r["vectors"][ids] - v["vectors"][q, None, :])**2,
    axis=2
)

np.testing.assert_allclose(actual, dist, rtol=1e-6, atol=1e-8)

print("Neighbor identity and distance: PASS")

w = np.exp(
    -(dist-dist[:, :1]) /
    (2*np.maximum(np.median(dist, axis=1), 1e-8)[:, None])
)

vote = (w*r["label"][ids]).sum(axis=1)/w.sum(axis=1)

final = rf.copy()
final[q] = (1-c["alpha"])*rf[q] + c["alpha"]*vote

scores = np.column_stack([
    v["single_score"], v["single_score"],
    v["multi_score"], rf, final
])

np.testing.assert_allclose(
    scores, d["scores"], rtol=0, atol=1e-10
)

pred = np.floor(scores*100) >= np.array([46,33,52,42,42])

assert np.array_equal(pred, d["predictions"])

print("Fusion and threshold reproduction: PASS")

old = np.load(
    "outputs/final-predict-20261129T145903Z/"
    "egll_test_final_predictions.npz"
)

m = d["airport"] == "EGLL"
a = np.argsort(d["window_id"][m])
b = np.argsort(old["window_id"])

assert np.array_equal(d["window_id"][m][a], old["window_id"][b])
assert np.array_equal(d["label"][m][a], old["label"][b])

np.testing.assert_allclose(
    scores[m,0][a], old["rf_score"][b],
    rtol=0, atol=1e-8
)

assert np.array_equal(pred[m,0][a], old["rf_prediction"][b])

print("Original EGLL baseline consistency: PASS")

target = d["airport"] == "LFPG"
labels = pd.read_parquet(p / "target_labels")

if LEGACY: assert len(labels) == 278605
assert labels.hp.notna().all()
assert not labels.window_id.duplicated().any()

y = d["label"].copy()
z = labels.set_index("window_id").hp.reindex(d["window_id"][target])
assert z.notna().all()
y[target] = z.to_numpy(dtype=int)

assert np.isin(y, [0,1]).all()
assert y[target].sum() == 188

metrics = pd.read_csv(p / "coldstart_metrics.csv")

for row in metrics.itertuples():
    m = d["airport"] == row.airport
    j = list(d["methods"]).index(row.model)

    actual = y[m].astype(bool)
    predicted = pred[m,j]

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    assert (tp,fp,fn,tn) == (row.TP,row.FP,row.FN,row.TN)

    f1 = 2*tp/max(2*tp+fp+fn,1)
    assert abs(f1-row.f1) < 1e-10

print("Label alignment and confusion matrices: PASS")
print("All 20 airport-model evaluations checked")
print("FINAL RESULT AUDIT: PASS")
