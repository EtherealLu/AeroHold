# 从航班元数据检查样本交集，避免仅凭相似呼号推断两个窗口属于同一次飞行。

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(sys.argv[1])

runs = {
    "EGLL": "egll-repacked-20261128T063419Z",
    "EGLC": "eglc-dual-20261127T124501Z",
    "EIDW": "eidw-repacked-20261128T080300Z",
    "LFPG": "lfpg-repacked-20261128T084348Z"
}

meta = {}

for a, run in runs.items():
    d = pd.read_parquet(p / "flight-metadata" / run)
    assert not d.trajectory_id.duplicated().any()
    meta[a] = d

def load_flights(path, airport):
    ids = pd.read_parquet(
        path, columns=["trajectory_id"]
    ).drop_duplicates()

    d = ids.merge(
        meta[airport], on="trajectory_id",
        how="left", validate="one_to_one",
        indicator=True
    )

    assert (d["_merge"] == "both").all()
    assert d.callsign.notna().all()
    assert (d.observed_callsigns == 1).all()

    d["callsign"] = d.callsign.str.strip().str.upper()
    assert d.callsign.str.len().gt(0).all()

    d["lo"] = pd.to_datetime(
        d.track_start, utc=True
    ).to_numpy(dtype="datetime64[s]").astype("int64")

    d["hi"] = pd.to_datetime(
        d.track_stop, utc=True
    ).to_numpy(dtype="datetime64[s]").astype("int64")

    assert (d.hi >= d.lo).all()

    return d

target = load_flights(
    p / "coldstart_scores/airport=LFPG", "LFPG"
)

if LEGACY: assert len(target) == 37082

flagged = set()

print(f"{'Airport':8s}{'Split':14s}"
      f"{'Flights':>10s}{'Overlaps':>12s}")

for a in ["EGLL", "EGLC", "EIDW"]:
    for s in ["train", "validation"]:
        src = load_flights(
            p / "retrieval-input" / a / f"split={s}", a
        )

        index = {
            c: (np.sort(g.lo), np.sort(g.hi))
            for c, g in src.groupby("callsign")
        }

        hits = set()

        for r in target.itertuples():
            if r.callsign not in index:
                continue

            lo, hi = index[r.callsign]

            overlap = (
                np.searchsorted(lo, r.hi, side="right")
                - np.searchsorted(hi, r.lo, side="left")
            )

            if overlap > 0:
                hits.add(r.trajectory_id)

        flagged.update(hits)

        print(f"{a:8s}{s:14s}"
              f"{len(src):10d}{len(hits):12d}")

pd.DataFrame({
    "trajectory_id": sorted(flagged)
}).to_csv(p / "metadata_overlap.csv", index=False)

print("Target flights:", len(target))
print("Metadata mapping: PASS")
print("Actual callsign-time overlaps:", len(flagged))
