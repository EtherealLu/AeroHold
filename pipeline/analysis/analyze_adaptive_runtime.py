# 按批次对齐固定桶与自适应桶的运行记录，避免把不同航班规模造成的耗时差当作算法收益。

import re
import csv
from pathlib import Path
from statistics import mean, median

p = max(
    Path("outputs").glob("egll-adaptive-full-*/adaptive.log"),
    key=lambda x: x.stat().st_mtime
)

log = p.read_text()

pattern = (
    r"ADAPTIVE_BATCH (\d+)/64 planning=([\d.]+)s "
    r"features=([\d.]+)s total=([\d.]+)s"
)

rows = {
    int(i)-1: tuple(map(float, (a,b,c)))
    for i,a,b,c in re.findall(pattern, log)
}

fixed = {
    int(i): float(t)
    for i,t in re.findall(
        r"FIXED_BENCHMARK batch=(\d+) seconds=([\d.]+)", log
    )
}

assert len(rows) == 64
assert set(fixed) == {0,16,32,48}

planning = sum(r[0] for r in rows.values())
features = sum(r[1] for r in rows.values())
total = sum(r[2] for r in rows.values())

print(f"Batches: {len(rows)}")
print(f"Planning: {planning:.3f} s")
print(f"Feature computation: {features:.3f} s")
print(f"Total batch time: {total:.3f} s")
print(f"Mean batch time: {mean(r[2] for r in rows.values()):.3f} s")
print(f"Median batch time: {median(r[2] for r in rows.values()):.3f} s")
print()

print(f"{'Batch':>5} {'Fixed':>10} {'Planning':>10} "
      f"{'Feature':>10} {'Total':>10} {'Change %':>10}")

result = []

for i,t in sorted(fixed.items()):
    a,b,c = rows[i]
    change = 100*(c/t-1)

    print(f"{i:5d} {t:10.3f} {a:10.3f} "
          f"{b:10.3f} {c:10.3f} {change:10.2f}")

    result.append([i,t,a,b,c,change])

t_fixed = sum(fixed.values())
t_feature = sum(rows[i][1] for i in fixed)
t_adaptive = sum(rows[i][2] for i in fixed)

print()
print(f"Fixed feature time: {t_fixed:.3f} s")
print(f"Adaptive feature time: {t_feature:.3f} s")
print(f"Adaptive total time: {t_adaptive:.3f} s")
print(f"Feature time change: {100*(t_feature/t_fixed-1):.2f}%")
print(f"Total time change: {100*(t_adaptive/t_fixed-1):.2f}%")

with (p.parent/"runtime_comparison.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow([
        "batch","fixed_s","planning_s",
        "feature_s","total_s","change_pct"
    ])
    w.writerows(result)

with (p.parent/"batch_runtime.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["batch","planning_s","feature_s","total_s"])
    w.writerows([i,*r] for i,r in sorted(rows.items()))
