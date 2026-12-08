"""Convert raw adsb.lol snapshots (JSONL) into arrival trajectories in the 4TU schema.

Steps and counts are printed as a data-quality report:
  raw positions -> stale/invalid removed -> duplicates removed -> segmented by gap
  -> EGLL arrivals kept (segment ends within 12 km of the airport below 3,000 ft).

Usage: python3 live_to_parquet.py RAW_DIR OUT.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EGLL = (51.4700, -0.4543)
MAX_STALE_S = 10      # adsb.lol seen_pos: seconds since the position was received
SEGMENT_GAP_S = 600   # a gap longer than this starts a new trajectory
MIN_DURATION_S = 600


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def main():
    raw_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows, polls = [], 0
    for path in sorted(raw_dir.glob("snapshots_*.jsonl")):
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            polls += 1
            now = rec["response"].get("now", rec["received_s"] * 1000) / 1000
            for ac in rec["response"].get("ac", []):
                rows.append((ac.get("hex"), (ac.get("flight") or "").strip(), now - ac.get("seen_pos", 1e9),
                             ac.get("seen_pos"), ac.get("lat"), ac.get("lon"), ac.get("alt_baro"),
                             ac.get("gs"), ac.get("track"), ac.get("baro_rate")))
    df = pd.DataFrame(rows, columns=["icao24", "callsign", "t", "seen_pos", "latitude", "longitude",
                                     "altitude", "groundspeed", "track", "vertical_rate"])
    report = {"api_polls": polls, "raw_positions": len(df), "aircraft_seen": df.icao24.nunique()}

    df["altitude"] = pd.to_numeric(df.altitude, errors="coerce")  # "ground" -> NaN
    ok = (df.seen_pos <= MAX_STALE_S) & df.latitude.notna() & df.longitude.notna() & df.icao24.notna()
    df = df[ok].copy()
    report["after_stale_invalid_filter"] = len(df)
    df["t"] = df.t.round().astype("int64")
    df = df.drop_duplicates(["icao24", "t"]).sort_values(["icao24", "t"])
    report["after_dedup"] = len(df)

    gap = df.groupby("icao24").t.diff().fillna(SEGMENT_GAP_S + 1)
    df["seg"] = (gap > SEGMENT_GAP_S).groupby(df.icao24).cumsum()
    df["callsign"] = df.groupby(["icao24", "seg"]).callsign.transform(
        lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else "")
    df["flight_id"] = df.callsign.where(df.callsign != "", df.icao24) + "_" + df.icao24 + "_" + df.seg.astype(str)

    last = df.groupby("flight_id").tail(1).set_index("flight_id")
    dur = df.groupby("flight_id").t.agg(lambda s: s.max() - s.min())
    end_km = haversine_km(last.latitude, last.longitude, *EGLL)
    arrivals = last.index[(end_km <= 12) & (last.altitude.fillna(0) <= 3000) & (dur.reindex(last.index) >= MIN_DURATION_S)]
    report["trajectories"] = int(df.flight_id.nunique())
    df = df[df.flight_id.isin(arrivals)].copy()
    report["egll_arrival_trajectories"] = int(df.flight_id.nunique())
    report["arrival_points"] = len(df)

    df["timestamp"] = pd.to_datetime(df.t, unit="s", utc=True)
    df["origin"] = None
    df["squawk"] = None
    cols = ["timestamp", "altitude", "callsign", "groundspeed", "icao24", "latitude", "longitude",
            "origin", "squawk", "track", "vertical_rate", "flight_id"]
    # Spark 3.5 cannot read nanosecond timestamps; write microseconds.
    df[cols].to_parquet(out, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
    if len(df):
        report["utc_start"] = str(df.timestamp.min())
        report["utc_end"] = str(df.timestamp.max())
    for k, v in report.items():
        print(f"{k}: {v}")
    print("LIVE_CONVERT_SUCCESS")


if __name__ == "__main__":
    main()
