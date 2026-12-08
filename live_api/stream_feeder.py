"""Feed ADS-B snapshots into a directory watched by Spark Structured Streaming.

replay: re-emit collected API snapshots one file per poll (speed-up factor, default 10x)
live:   poll the adsb.lol API every --interval seconds and emit each response as a new file

Usage: python3 stream_feeder.py replay RAW_DIR STREAM_DIR [--speedup 10]
       python3 stream_feeder.py live STREAM_DIR [--minutes 15 --interval 10]
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

URL = "https://api.adsb.lol/v2/point/51.4700/-0.4543/40"


def emit(out, i, body):
    tmp = out / f".tmp-{i:06d}.json"
    tmp.write_text(json.dumps(body, separators=(",", ":")))
    os.replace(tmp, out / f"snap-{i:06d}.json")  # atomic: Spark never sees a half-written file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "live"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--speedup", type=float, default=10)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--interval", type=float, default=10)
    a = ap.parse_args()
    out = Path(a.paths[-1])
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "replay":
        recs = [json.loads(l) for f in sorted(Path(a.paths[0]).glob("snapshots_*.jsonl")) for l in f.open()]
        for i, r in enumerate(recs):
            emit(out, i, r["response"])
            if i + 1 < len(recs):
                time.sleep(max(0.0, (recs[i + 1]["received_s"] - r["received_s"]) / a.speedup))
            if i % 30 == 0:
                print(f"replayed {i + 1}/{len(recs)}", flush=True)
    else:
        stop, i = time.time() + a.minutes * 60, 0
        while time.time() < stop:
            t0 = time.time()
            try:
                req = urllib.request.Request(URL, headers={"User-Agent": "bigdata-course-project/1.0"})
                emit(out, i, json.loads(urllib.request.urlopen(req, timeout=20).read()))
                i += 1
            except Exception as e:
                print("poll failed:", e, flush=True)
            time.sleep(max(0.0, a.interval - (time.time() - t0)))
    print("FEEDER_DONE", flush=True)


if __name__ == "__main__":
    main()
