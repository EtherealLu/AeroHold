import os
# 扩展跨机场对照，比较本地拟合与分数校准对窗口排序和事件识别的影响。

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path("outputs/final-predict-20261129T145903Z")
d = dict(np.load(p / "eglc_transfer_final_predictions.npz"))
v = dict(np.load(p / "eglc_transfer_vectors.npz"))

assert np.array_equal(d["window_id"], v["window_id"])

y = d["label"].astype(bool)
flight = d["flight"]
rf = d["rf_score"]
complete = v["complete"].astype(bool)

positive = np.unique(flight[y])
negative = np.setdiff1d(np.unique(flight), positive)

assert len(positive) == 17
if LEGACY: assert len(y) == 35180

rng = np.random.default_rng(42)
folds = np.full(len(y), -1, dtype=int)

for group in [positive, negative]:
    for i, ids in enumerate(np.array_split(rng.permutation(group), 5)):
        folds[np.isin(flight, ids)] = i

assert (folds >= 0).all()

def best_threshold(score, label):
    order = np.argsort(-score, kind="stable")
    s = score[order]
    z = label[order]
    end = np.r_[np.flatnonzero(np.diff(s) != 0), len(s)-1]
    tp = np.cumsum(z)[end]
    f1 = 2*tp / (end+1+z.sum())
    return s[end[np.argmax(f1)]]

def sigmoid(z):
    return 1 / (1+np.exp(-np.clip(z, -35, 35)))

def fit_calibrator(x, y):
    w = np.zeros(x.shape[1])
    penalty = np.diag([0, .001, .001])

    for _ in range(100):
        s = sigmoid(x @ w)
        g = x.T @ (s-y)/len(y) + penalty @ w
        h = (x.T * (s*(1-s))) @ x/len(y) + penalty
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break

    return w

s = np.clip(rf, 1e-6, 1-1e-6)
x = np.column_stack([np.log(s/(1-s)), complete])

threshold_pred = np.zeros(len(y), dtype=bool)
quality_pred = np.zeros(len(y), dtype=bool)
quality_score = np.zeros(len(y))

params = []

for i in range(5):
    train = folds != i
    test = folds == i

    assert not set(flight[train]) & set(flight[test])

    cut = best_threshold(rf[train], y[train])
    threshold_pred[test] = rf[test] >= cut

    mu = x[train].mean(axis=0)
    sd = np.maximum(x[train].std(axis=0), 1e-8)
    z = np.column_stack([np.ones(len(y)), (x-mu)/sd])

    w = fit_calibrator(z[train], y[train])
    score = sigmoid(z @ w)
    cut_quality = best_threshold(score[train], y[train])

    quality_score[test] = score[test]
    quality_pred[test] = score[test] >= cut_quality

    params.append([
        i, len(np.unique(flight[test & y])),
        cut, cut_quality, *w
    ])

param = pd.DataFrame(params, columns=[
    "fold", "test_positive_flights", "rf_threshold",
    "quality_threshold", "intercept", "rf_coef", "quality_coef"
])

print(param.round(5).to_string(index=False))

methods = {
    "RF-Direct": d["rf_prediction"].astype(bool),
    "RF-KNN-Direct": d["final_prediction"].astype(bool),
    "RF-Threshold": threshold_pred,
    "RF-Quality-Calibrated": quality_pred
}

def merge(mask):
    events = defaultdict(list)

    for i in np.flatnonzero(mask):
        events[flight[i]].append(
            (int(d["base_lo"][i]), int(d["base_hi"][i])+1)
        )

    for f, intervals in events.items():
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        events[f] = merged

    return events

def event_metrics(a, b):
    na = sum(map(len, a.values()))
    nb = sum(map(len, b.values()))
    duration = sum(hi-lo for e in a.values() for lo, hi in e)
    duration += sum(hi-lo for e in b.values() for lo, hi in e)

    matched = intersection = 0

    for f in a.keys() & b.keys():
        candidates = []

        for i, (lo, hi) in enumerate(a[f]):
            for j, (u, v) in enumerate(b[f]):
                overlap = max(0, min(hi,v)-max(lo,u))
                intersection += overlap
                iou = overlap / (hi-lo+v-u-overlap)

                if iou >= .5:
                    candidates.append((iou,i,j))

        used_a, used_b = set(), set()

        for iou,i,j in sorted(candidates, reverse=True):
            if i not in used_a and j not in used_b:
                matched += 1
                used_a.add(i)
                used_b.add(j)

    return na, nb, matched, 2*matched/max(na+nb,1), intersection/max(duration-intersection,1)


vectors = v["vectors"].astype(float)
assert vectors.shape == (len(y), 9)

vectors[~complete] = np.nan
vectors[~np.isfinite(vectors)] = np.nan

local_x = np.column_stack([vectors, complete])
transfer_x = np.column_stack([vectors, complete, x[:, 0]])

def fit_local(data, train, test):
    mu = np.nanmean(data[train], axis=0)
    sd = np.maximum(np.nanstd(data[train], axis=0), 1e-8)

    z = np.nan_to_num((data-mu)/sd)
    z = np.column_stack([np.ones(len(y)), z])

    a = z[train]
    b = y[train]

    w = np.zeros(a.shape[1])
    penalty = np.eye(a.shape[1]) * .001
    penalty[0, 0] = 0

    for _ in range(100):
        score = sigmoid(a @ w)
        g = a.T @ (score-b)/len(b) + penalty @ w
        h = (a.T * (score*(1-score))) @ a/len(b) + penalty
        step = np.linalg.solve(h, g)
        w -= step

        if np.max(np.abs(step)) < 1e-8:
            break

    return sigmoid(z[test] @ w)

def nested_cv(data):
    score = np.zeros(len(y))
    pred = np.zeros(len(y), dtype=bool)

    for outer in range(5):
        train = folds != outer
        test = folds == outer
        inner_score = np.zeros(len(y))

        for inner in range(5):
            if inner == outer:
                continue

            a = train & (folds != inner)
            b = folds == inner

            inner_score[b] = fit_local(data, a, b)

        cut = best_threshold(inner_score[train], y[train])
        score[test] = fit_local(data, train, test)
        pred[test] = score[test] >= cut

    return score, pred

local_score, local_pred = nested_cv(local_x)
hybrid_score, hybrid_pred = nested_cv(transfer_x)

methods["Target-LR"] = local_pred
methods["Transfer-LR"] = hybrid_pred

def average_precision(score, label):
    order = np.argsort(-score, kind="stable")
    s = score[order]
    z = label[order]
    idx = np.r_[np.flatnonzero(np.diff(s) != 0), len(s)-1]
    tp = np.cumsum(z)[idx]
    recall = tp/z.sum()
    precision = tp/(idx+1)
    return np.sum(np.diff(np.r_[0, recall])*precision)

ap_rows = []

for name, score in [
    ("RF-Direct", rf),
    ("RF-Quality-Calibrated", quality_score),
    ("Target-LR", local_score),
    ("Transfer-LR", hybrid_score)
]:
    ap = [
        average_precision(score[folds == i], y[folds == i])
        for i in range(5)
    ]

    ap_rows.append([name, *ap, np.mean(ap)])

ap_table = pd.DataFrame(ap_rows, columns=[
    "method", "fold0", "fold1", "fold2", "fold3", "fold4", "mean_AP"
])

print()
print(ap_table.round(5).to_string(index=False))
ap_table.to_csv(p / "transfer_extended_ap.csv", index=False)

reference = merge(y)
rows = []

for name, pred in methods.items():
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())

    rows.append([
        name, tp, fp, fn,
        tp/max(tp+fp,1),
        tp/max(tp+fn,1),
        2*tp/max(2*tp+fp+fn,1),
        *event_metrics(reference, merge(pred))
    ])

result = pd.DataFrame(rows, columns=[
    "method", "TP", "FP", "FN", "precision", "recall", "f1",
    "reference_events", "predicted_events", "matched_events",
    "event_f1", "temporal_iou"
])

print()
print(result.round(5).to_string(index=False))

param.to_csv(p / "transfer_extended_params.csv", index=False)
result.to_csv(p / "transfer_extended_metrics.csv", index=False)

np.savez_compressed(
    p / "transfer_extended_predictions.npz",
    window_id=d["window_id"],
    flight=flight, fold=folds, label=y,
    threshold_prediction=threshold_pred,
    quality_prediction=quality_pred,
    quality_score=quality_score, local_score=local_score,hybrid_score=hybrid_score, local_prediction=local_pred,hybrid_prediction=hybrid_pred
)
