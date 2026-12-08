"""Poll the adsb.lol public API around Heathrow and append raw snapshots as JSONL.

Each line is one API response plus the local receive time, so the raw evidence is kept
unchanged; conversion to trajectories happens later in live_to_parquet.py.

Usage: python3 collect_adsb_live.py OUT_DIR [--minutes 120] [--interval 5]
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://api.adsb.lol/v2/point/51.4700/-0.4543/40"  # EGLL ARP, 40 NM radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--interval", type=float, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stop = time.time() + a.minutes * 60
    ok = fail = 0
    while time.time() < stop:
        t0 = time.time()
        day = datetime.now(timezone.utc).strftime("%Y%m%dT%H")
        out.mkdir(parents=True, exist_ok=True)  # survive the directory being removed mid-run
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "bigdata-course-project/1.0"})
            body = json.loads(urllib.request.urlopen(req, timeout=20).read())
            rec = {"received_s": t0, "source": "adsb.lol", "url": URL, "response": body}
            with open(out / f"snapshots_{day}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            ok += 1
        except Exception as e:  # keep polling; failures are counted and logged
            fail += 1
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"{datetime.now(timezone.utc).isoformat()} {type(e).__name__} {e}\n")
        if (ok + fail) % 60 == 0:
            print(f"{datetime.now(timezone.utc):%H:%M:%S} UTC ok={ok} fail={fail}", flush=True)
        time.sleep(max(0.0, a.interval - (time.time() - t0)))
    print(f"COLLECTION_DONE ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
