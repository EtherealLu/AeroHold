# 比较不同机场记录的时间区间，排查同一航程在跨机场评估中的重叠风险。

import os
import sys
import pandas as pd
from pathlib import Path
from bisect import bisect_left, bisect_right
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(sys.argv[1])
cols = ["trajectory_id", "base_lo", "base_hi"]

def spans(path):
    d = pd.read_parquet(path, columns=cols)
    d = d.groupby("trajectory_id", as_index=False).agg(
        lo=("base_lo", "min"),
        hi=("base_hi", "max")
    )
    d["callsign"] = (
        d.trajectory_id.astype(str)
        .str.replace(r"_[^_]+$", "", regex=True)
        .str.strip().str.upper()
    )
    return d

target = spans(p / "coldstart_scores/airport=LFPG")
if LEGACY: assert len(target) == 37082

flagged = set()

print(f"{'Airport':8s}{'Split':14s}{'Flights':>10s}"
      f"{'Overlaps':>12s}")

for a in ["EGLL", "EGLC", "EIDW"]:
    for s in ["train", "validation"]:
        src = spans(p / "retrieval-input" / a / f"split={s}")

        index = {
            c: (sorted(g.lo), sorted(g.hi))
            for c, g in src.groupby("callsign")
        }

        hits = set()

        for r in target.itertuples():
            if r.callsign not in index:
                continue

            starts, ends = index[r.callsign]

            n = (bisect_right(starts, r.hi)
                 - bisect_left(ends, r.lo))

            if n > 0:
                hits.add(r.trajectory_id)

        flagged.update(hits)

        print(f"{a:8s}{s:14s}{len(src):10d}{len(hits):12d}")

print("Target flights:", len(target))
print("Potential overlapping flights:", len(flagged))

pd.DataFrame({
    "trajectory_id": sorted(flagged)
}).to_csv(p / "cross_airport_overlap.csv", index=False)
