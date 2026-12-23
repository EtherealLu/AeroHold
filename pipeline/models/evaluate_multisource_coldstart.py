# 在推理结束后接回留出机场标签，分别核对窗口分类、连续事件和源机场宏平均指标。

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(sys.argv[1])
d = dict(np.load(p / "coldstart_predictions.npz"))

airport = d["airport"]
flight = d["flight"]
y = d["label"].copy()

target = airport == "LFPG"
labels = pd.read_parquet(p / "target_labels")

if LEGACY: assert len(labels) == 278605
assert not labels.window_id.duplicated().any()
assert (labels.airport == "LFPG").all()
assert labels.hp.notna().all()

mapping = labels.set_index("window_id").hp

z = mapping.reindex(d["window_id"][target])

assert z.notna().all()

y[target] = z.to_numpy(dtype=np.int8)

assert np.isin(y,[0,1]).all()
assert len(labels) == int(target.sum()) > 0
if LEGACY: assert y[target].sum() == 188

y = y.astype(bool)

def average_precision(score, label):
    order = np.argsort(-score,kind="stable")
    s = score[order]
    z = label[order]

    idx = np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    tp = np.cumsum(z)[idx]
    recall = tp/z.sum()
    precision = tp/(idx+1)

    return np.sum(np.diff(np.r_[0,recall])*precision)

def merge(mask):
    events = defaultdict(list)

    for i in np.flatnonzero(mask):
        events[flight[i]].append(
            (int(d["base_lo"][i]),int(d["base_hi"][i])+1)
        )

    for f, intervals in events.items():
        merged = []

        for lo,hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1],hi)
            else:
                merged.append([lo,hi])

        events[f] = merged

    return events

def evaluate_events(a,b):
    na = sum(map(len,a.values()))
    nb = sum(map(len,b.values()))

    duration = sum(
        hi-lo for e in a.values() for lo,hi in e
    ) + sum(
        hi-lo for e in b.values() for lo,hi in e
    )

    matched = 0
    intersection = 0

    for f in a.keys() & b.keys():
        candidates = []

        for i,(lo,hi) in enumerate(a[f]):
            for j,(u,v) in enumerate(b[f]):
                overlap = max(0,min(hi,v)-max(lo,u))
                intersection += overlap

                iou = overlap/(hi-lo+v-u-overlap)

                if iou >= .5:
                    candidates.append((iou,i,j))

        used_a,used_b = set(),set()

        for _,i,j in sorted(candidates,reverse=True):
            if i not in used_a and j not in used_b:
                matched += 1
                used_a.add(i)
                used_b.add(j)

    return [
        na,nb,matched,
        2*matched/max(na+nb,1),
        intersection/max(duration-intersection,1)
    ]

rows = []

for a in ["EGLL","EGLC","EIDW","LFPG"]:
    m = airport == a
    reference = merge(m & y)

    for j,name in enumerate(d["methods"]):
        pred = d["predictions"][:,j].astype(bool)

        tp = int((m & y & pred).sum())
        fp = int((m & ~y & pred).sum())
        fn = int((m & y & ~pred).sum())
        tn = int((m & ~y & ~pred).sum())

        rows.append([
            a,name,tp,fp,fn,tn,
            tp/max(tp+fp,1),
            tp/max(tp+fn,1),
            2*tp/max(2*tp+fp+fn,1),
            average_precision(d["scores"][m,j],y[m]),
            *evaluate_events(reference,merge(m & pred))
        ])

result = pd.DataFrame(rows,columns=[
    "airport","model","TP","FP","FN","TN",
    "precision","recall","f1","AP",
    "reference_events","predicted_events","matched_events",
    "event_f1","temporal_iou"
])

result.to_csv(p / "coldstart_metrics.csv",index=False)

cols = ["f1","AP","event_f1","temporal_iou"]

macro = result[result.airport!="LFPG"].groupby(
    "model",sort=False
)[cols].mean()

macro.to_csv(p / "source_test_macro.csv")

print("LFPG held-out airport")
print("Windows:",target.sum())
print("Reference positive windows:",y[target].sum())
print()

print(result[result.airport=="LFPG"][
    ["model","TP","FP","FN","precision","recall",*cols]
].round(5).to_string(index=False))

print()
print("Window F1 by airport")
print(result.pivot(
    index="model",columns="airport",values="f1"
).round(5).to_string())

print()
print("Source-airport test macro")
print(macro.round(5).to_string())
