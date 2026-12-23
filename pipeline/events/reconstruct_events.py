# 同一航班内合并阳性区间，用事件一对一匹配和累计时间交并比分别评价次数与时长。

import sys
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

root = Path(sys.argv[1])

def merge(intervals):
    result = []

    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])

    return result

def build_events(data, positive):
    groups = defaultdict(list)

    for i in np.flatnonzero(positive):
        flight = str(data["flight"][i])
        lo = int(data["base_lo"][i])
        # 输入的终止秒包含在窗口内。转成左闭右开区间后，时长可直接相减。
        hi = int(data["base_hi"][i]) + 1

        assert 0 < hi-lo <= 600

        groups[flight].append((lo, hi))

    return {
        flight: merge(intervals)
        for flight, intervals in groups.items()
    }

def duration(events):
    return sum(
        hi-lo
        for intervals in events.values()
        for lo, hi in intervals
    )

def compare(ref, pred):
    intersection = 0
    matched = 0

    for flight in ref.keys() & pred.keys():
        a = ref[flight]
        b = pred[flight]

        i = j = 0
        candidates = []

        while i < len(a) and j < len(b):
            lo = max(a[i][0], b[j][0])
            hi = min(a[i][1], b[j][1])
            overlap = max(0, hi-lo)

            intersection += overlap

            if overlap:
                union = (
                    a[i][1]-a[i][0]
                    + b[j][1]-b[j][0]
                    - overlap
                )

                iou = overlap / union

                if iou >= 0.5:
                    candidates.append((iou, i, j))

            if a[i][1] <= b[j][1]:
                i += 1
            else:
                j += 1

        # 按 IoU 从高到低做一对一匹配，防止一次等待被拆成多个预测后重复记为命中。
        used_a = set()
        used_b = set()

        for iou, i, j in sorted(
            candidates, reverse=True
        ):
            if i not in used_a and j not in used_b:
                matched += 1
                used_a.add(i)
                used_b.add(j)

    n_ref = sum(map(len, ref.values()))
    n_pred = sum(map(len, pred.values()))

    ref_seconds = duration(ref)
    pred_seconds = duration(pred)

    union = ref_seconds + pred_seconds - intersection

    precision = matched / max(n_pred, 1)
    recall = matched / max(n_ref, 1)

    return {
        "reference_events": n_ref,
        "predicted_events": n_pred,
        "matched_events": matched,
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": 2*precision*recall /
                    max(precision+recall, 1e-12),
        "temporal_iou": intersection / max(union, 1),
        "reference_hours": ref_seconds / 3600,
        "predicted_hours": pred_seconds / 3600
    }

metrics = []
records = []

for name in ["egll_test", "eglc_transfer"]:
    data = dict(np.load(
        root / f"{name}_final_predictions.npz"
    ))

    assert np.all(data["base_hi"] >= data["base_lo"])

    ref = build_events(data, data["label"] == 1)

    methods = {
        "Reference": ref,
        "Rule": build_events(
            data, data["prediction_Rule"] == 1
        ),
        "RF-Multi": build_events(
            data, data["rf_prediction"] == 1
        ),
        "RF-KNN-Adaptive": build_events(
            data, data["final_prediction"] == 1
        )
    }

    print()
    print(name)
    print(f"{'Method':20s} {'Events':>7s} "
          f"{'Event-F1':>10s} {'Time-IoU':>10s} "
          f"{'Hours':>10s}")

    for method, events in methods.items():
        for flight, intervals in events.items():
            for lo, hi in intervals:
                records.append({
                    "dataset": name,
                    "method": method,
                    "flight": flight,
                    "start_s": lo,
                    "end_s_exclusive": hi,
                    "duration_s": hi-lo
                })

        if method == "Reference":
            print(f"Reference events: "
                  f"{sum(map(len, events.values()))}")
            continue

        row = {
            "dataset": name,
            "method": method,
            **compare(ref, events)
        }

        metrics.append(row)

        print(
            f"{method:20s} "
            f"{row['predicted_events']:7d} "
            f"{row['event_f1']:10.6f} "
            f"{row['temporal_iou']:10.6f} "
            f"{row['predicted_hours']:10.2f}"
        )

for filename, rows in [
    ("event_metrics.csv", metrics),
    ("holding_events.csv", records)
]:
    with open(root / filename, "w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

print()
print("Exported event records:", len(records))
print("EVENT_RECONSTRUCTION_SUCCESS")
