"""Export today's API run into viz/public/operations-assets/live_candidates.json for screen.html.

Usage: python export_live_screen.py outputs/live-XXXX live_api/raw
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

run, raw = Path(sys.argv[1]), Path(sys.argv[2])
funnel = {}
for line in (run / "convert.log").read_text().splitlines():
    m = re.match(r"(\w+): (.+)", line)
    if m:
        funnel[m.group(1)] = int(m.group(2)) if m.group(2).isdigit() else m.group(2)
summary = json.loads((run / "live_summary.json").read_text())
events = json.loads((run / "live_events.json").read_text())
pts = pd.read_parquet(run / "live_egll.parquet")
pts["t"] = (pd.to_datetime(pts.timestamp, utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
out = []
for e in events:
    p = pts[pts.flight_id == e["trajectory_id"]].sort_values("t")
    out.append({**e, "name": e["trajectory_id"].split("_")[0],
                "points": [[int(r.t), round(r.latitude, 5), round(r.longitude, 5),
                            None if pd.isna(r.altitude) else int(r.altitude),
                            None if pd.isna(r.groundspeed) else int(r.groundspeed)] for r in p.itertuples()]})
per_minute = Counter()
for f in sorted(raw.glob("snapshots_*.jsonl")):
    for line in f.open():
        rec = json.loads(line)
        minute = datetime.fromtimestamp(rec["received_s"], timezone.utc).strftime("%Y-%m-%d %H:%M")
        per_minute[minute] += len(rec["response"].get("ac", []))
dst = Path("viz/public/operations-assets/live_candidates.json")
dst.write_text(json.dumps({"summary": summary, "funnel": funnel, "events": out,
                           "per_minute": sorted(per_minute.items())}, ensure_ascii=False))
print(dst, dst.stat().st_size, "bytes;", len(out), "events;", len(per_minute), "minutes")
print("LIVE_SCREEN_EXPORT_SUCCESS")
