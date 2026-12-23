"""对留存的 ADS-B 轮询记录逐批运行 Detector，导出离线展示快照。"""
import argparse
import json
import math
import tempfile
from collections import deque
from datetime import datetime
from pathlib import Path

from stream_detect import Detector, publish_status


def points(snapshot):
    for row in snapshot.get("ac", []):
        try:
            lat, lon, track, age = (float(row[k]) for k in ("lat", "lon", "track", "seen_pos"))
            if not all(map(math.isfinite, (lat, lon, track, age))) or not 0 <= age <= 10 or not row.get("hex"):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        try:
            alt = float(row.get("alt_baro"))
        except (TypeError, ValueError):
            alt = None
        yield {"hex": row["hex"], "flight": (row.get("flight") or "").strip(),
               "t": int(snapshot["now"] / 1000 - age), "lat": lat, "lon": lon,
               "track": track, "alt": alt}


def export(raw, target, through=None):
    files = sorted(raw.glob("snapshots_*.jsonl"))
    if not files:
        raise SystemExit(f"未找到采集记录：{raw}")
    det = Detector()
    batches = deque(maxlen=60)
    bid = -1
    for path in files:
        with path.open(encoding="utf-8") as source:
            for line in source:
                snapshot = json.loads(line)["response"]
                if through is not None and snapshot["now"] / 1000 > through:
                    break
                positions = list(points(snapshot))
                bid += 1
                for alert in det.feed(positions):
                    alert["batch"] = bid
                if not positions:
                    continue
                batches.append({"batch": bid, "rows": len(positions), "event_time_s": det.now})
    if not batches:
        raise SystemExit("采集记录中没有有效位置")

    # 快照只生成一次，原始回放批次不包含 Spark 调度时间。
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        last = batches.pop()
        publish_status(Path(tmp), det, last["batch"], last["rows"], 0, batches)
        payload = json.loads((Path(tmp) / "status.json").read_text(encoding="utf-8"))
    payload["batch_ms"] = None
    payload["mode"] = "recorded"
    payload["provenance"] = {"kind": "detector_replay", "source_files": [p.name for p in files],
                             "through_epoch_s": through}
    target.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--through", type=datetime.fromisoformat, help="回放截止时间，含时区")
    args = parser.parse_args()
    if args.through is not None and args.through.tzinfo is None:
        parser.error("--through 需要时区，例如 2026-12-06T08:02:14Z")
    export(args.raw, args.target, args.through.timestamp() if args.through else None)
