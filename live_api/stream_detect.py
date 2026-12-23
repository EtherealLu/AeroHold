"""Online holding alerts from ADS-B snapshots (Spark Structured Streaming).

Each micro-batch reads the new snapshot files, explodes the aircraft list, drops stale
positions and merges them into a per-aircraft 12-minute buffer held on the driver
(~100 aircraft, so driver-side state is fine; widen the coverage and this needs
distributed state).

Positions in each micro-batch are ordered by event time and duplicate seconds are
merged. A gap larger than 30 s starts a new segment. Each new observation advances
the segment's 6-minute window. Thresholds are net turn >= 300 deg, consistency >= 0.8,
closure >= 0.6, median altitude >= 5000 ft, span >= 300 s, at least 10 points and
within 75 km of EGLL. One alert per segment: the sliding window moving, late points
and old batches do not raise the same event again. An aircraft alerts again after a
new segment starts or after its state expires (no positions for 12 minutes).
Restarting the process clears the in-memory state, so an already alerted aircraft
can alert again; alerts.jsonl is append-only.

Usage: spark-submit --master local[2] stream_detect.py STREAM_DIR OUT_DIR
"""
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median

EGLL = (51.4700, -0.4543)
BUFFER_S, WINDOW_S, MAX_GAP = 720, 360, 30
MIN_POINTS = 10
NET_MIN, CONS_MIN, CLOSURE_MIN = 300.0, 0.8, 0.6
ALT_MIN, SPAN_MIN, DIST_KM = 5000.0, 300.0, 75.0


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def sort_points(points):
    """按事件时间排序，同一秒只保留一条（后到的覆盖先到的）。"""
    by_t = {}
    for p in points:
        by_t[int(p["t"])] = p
    return [by_t[t] for t in sorted(by_t)]


def split_segments(pts, max_gap=MAX_GAP):
    """连续航段；相邻点间隔大于 max_gap 秒就切开。"""
    segs = []
    for p in pts:
        if segs and p["t"] - segs[-1][-1]["t"] <= max_gap:
            segs[-1].append(p)
        else:
            segs.append([p])
    return segs


def window_metrics(seg):
    """取航段最后 WINDOW_S 秒的点，返回该窗口的几何指标。"""
    end = seg[-1]["t"]
    win = [p for p in seg if p["t"] >= end - WINDOW_S]
    signed = absolute = 0.0
    for a, b in zip(win, win[1:]):
        d = (b["track"] - a["track"] + 180) % 360 - 180
        signed += d
        absolute += abs(d)
    span = win[-1]["t"] - win[0]["t"]
    path = sum(km(a["lat"], a["lon"], b["lat"], b["lon"]) for a, b in zip(win, win[1:]))
    disp = km(win[0]["lat"], win[0]["lon"], win[-1]["lat"], win[-1]["lon"])
    # 折返或盘旋的起终点间距通常远小于沿途累计航程。
    closure = 1 - disp / path if path > 0 else 0.0
    alts = [p["alt"] for p in win if p.get("alt") is not None and math.isfinite(p["alt"])]
    alt = median(alts) if alts else 0.0
    return {
        "net_turn": abs(signed),
        "consistency": abs(signed) / absolute if absolute else 0.0,
        "span": span,
        "points": len(win),
        "closure": closure,
        "alt": alt,
        "window_start": win[0]["t"],
        "window_end": win[-1]["t"],
        "lat": win[-1]["lat"],
        "lon": win[-1]["lon"],
        "callsign": next((p.get("flight") for p in reversed(win) if p.get("flight")), ""),
    }


def is_hold(m):
    return (m["points"] >= MIN_POINTS and m["span"] >= SPAN_MIN
            and m["net_turn"] >= NET_MIN and m["consistency"] >= CONS_MIN
            and m["closure"] >= CLOSURE_MIN and m["alt"] >= ALT_MIN
            and km(m["lat"], m["lon"], *EGLL) <= DIST_KM)


class Detector:
    """按 hex 维护缓冲区、当前段的告警状态和历史告警列表。"""

    def __init__(self):
        self.state = {}
        self.active = set()
        self.history = []
        self.now = None

    def feed(self, points, now=None):
        """按 ICAO hex 合并本批观测，仅返回首次触发的航段告警。"""
        by_aircraft = {}
        for p in points:
            by_aircraft.setdefault(p["hex"], []).append(p)

        latest = self.now
        cutoff = self.now - BUFFER_S if self.now is not None else -math.inf
        new = []
        for h, batch in by_aircraft.items():
            pts = self.state.get(h, {})
            previous = max(pts, default=None)
            for p in sort_points(batch):
                t = p["t"]
                if t < cutoff:
                    continue
                latest = t if latest is None else max(latest, t)
                if previous is not None and t <= previous:
                    # 迟到点只能补当前段，不能重新打开已结束的航段。
                    if t >= min(pts):
                        pts[t] = p
                    continue
                if previous is not None and t - previous > MAX_GAP:
                    pts.clear()
                    self.active.discard(h)
                pts[t] = p
                previous = t
                for expired in [s for s in pts if s < t - BUFFER_S]:
                    del pts[expired]
                if h not in self.active and len(pts) >= MIN_POINTS and t - min(pts) >= SPAN_MIN:
                    metrics = window_metrics(sort_points(pts.values()))
                    if is_hold(metrics):
                        new.append(self.alert(h, metrics))
            if pts:
                self.state[h] = pts

        self.now = max((t for t in (latest, now) if t is not None), default=None)
        if self.now is not None:
            for h, pts in list(self.state.items()):
                for expired in [s for s in pts if s < self.now - BUFFER_S]:
                    del pts[expired]
                if not pts:
                    del self.state[h]
                    self.active.discard(h)

        new.sort(key=lambda a: a["window_end"])
        self.history.extend(new)
        return new

    def alert(self, h, m):
        self.active.add(h)
        return {
            "hex": h,
            "callsign": m["callsign"] or h,
            "alert_utc": time.strftime("%H:%M:%S", time.gmtime(m["window_end"])),
            "net_turn": round(m["net_turn"]),
            "consistency": round(m["consistency"], 2),
            "closure": round(m["closure"], 2),
            "alt_ft": round(m["alt"]),
            "points": m["points"],
            "lat": round(m["lat"], 4),
            "lon": round(m["lon"], 4),
            "window_start": m["window_start"],
            "window_end": m["window_end"],
            "event_id": "%s-%d" % (h, m["window_start"]),
            "batch": None,
        }


def snapshot_schema():
    from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

    aircraft = StructType([
        StructField(name, StringType() if name in {"hex", "flight", "alt_baro"} else DoubleType())
        for name in ("hex", "flight", "lat", "lon", "track", "alt_baro", "gs", "seen_pos")
    ])
    return StructType([
        StructField("now", DoubleType()),
        StructField("ac", ArrayType(aircraft)),
    ])


def publish_status(out, det, bid, rows, elapsed_ms, batches):
    """发布一份完整快照，避免页面读到正在写入的 JSON。"""
    latest = det.now
    status = {
        "batch": bid,
        "rows": rows,
        "aircraft": sum(max(pts) >= latest - 60 for pts in det.state.values()) if latest is not None else 0,
        "event_time_s": latest,
        "event_time_utc": time.strftime("%H:%M:%S", time.gmtime(latest)) if latest is not None else None,
        "alerts_total": len(det.history),
        "batch_ms": round(elapsed_ms, 1),
    }
    batches.append({"batch": bid, "rows": rows, "event_time_s": status["event_time_s"]})
    tracks = []
    for hex_id, points in det.state.items():
        recent = [p for p in sort_points(points.values()) if p["t"] >= latest - WINDOW_S]
        for segment in split_segments(recent):
            segment = [p for p in segment if km(*EGLL, p["lat"], p["lon"]) <= DIST_KM]
            if not segment:
                continue
            tracks.append({
                "hex": hex_id,
                "callsign": segment[-1].get("flight") or hex_id,
                "points": [[p["lon"], p["lat"], p["t"],
                            p["alt"] if p.get("alt") is not None and math.isfinite(p["alt"]) else None]
                           for p in segment],
            })
    payload = {
        **status,
        "airport": {"code": "EGLL", "name": "伦敦希思罗机场", "lat": EGLL[0], "lon": EGLL[1]},
        "window_s": WINDOW_S,
        "batches": list(batches),
        "alerts": det.history[-100:],
        "tracks": tracks,
    }
    tmp = out / ".status.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out / "status.json")
    return status


def run(stream_dir, out_dir):
    from pyspark.sql import SparkSession, functions as F

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    det = Detector()
    batches = deque(maxlen=60)

    def batch(df, bid):
        t0 = time.time()
        rows = df.collect()
        pts = []
        for r in rows:
            try:
                alt = float(r.alt_baro)
            except (TypeError, ValueError):
                alt = None              # "ground" or missing
            if not all(math.isfinite(v) for v in (r.lat, r.lon, r.track)):
                continue
            pts.append({
                "hex": r.hex, "flight": (r.flight or "").strip(), "t": int(r.t),
                "lat": r.lat, "lon": r.lon, "track": r.track, "alt": alt,
            })
        new = det.feed(pts)
        for a in new:
            a["batch"] = bid
        ms = (time.time() - t0) * 1000
        with open(out / "alerts.jsonl", "a", encoding="utf-8") as f:
            for a in new:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
        status = publish_status(out, det, bid, len(pts), ms, batches)
        msg = " ".join("%s(net %s, cons %s)" % (a["callsign"], a["net_turn"], a["consistency"]) for a in new)
        print("[batch %3d] event %s UTC | rows %4d | aircraft %3d | alerts %d %s | %.0f ms" % (
            bid, status["event_time_utc"], len(pts), status["aircraft"], len(det.history),
            ("NEW: " + msg) if new else "", ms), flush=True)

    spark = (SparkSession.builder.appName("ADSB-Streaming-Holding-Alert")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    schema = snapshot_schema()
    stream = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 6).json(stream_dir)
              .select("now", F.explode("ac").alias("a"))
              .select(F.col("a.hex").alias("hex"), F.col("a.flight").alias("flight"),
                      (F.col("now") / 1000 - F.col("a.seen_pos")).cast("long").alias("t"),
                      F.col("a.lat").alias("lat"), F.col("a.lon").alias("lon"),
                      F.col("a.track").alias("track"), F.col("a.alt_baro").alias("alt_baro"),
                      F.col("a.seen_pos").alias("seen_pos"))
              .where("0 <= seen_pos AND seen_pos <= 10 AND hex IS NOT NULL AND t IS NOT NULL "
                     "AND lat IS NOT NULL AND lon IS NOT NULL AND track IS NOT NULL"))
    q = (stream.writeStream.foreachBatch(batch).trigger(processingTime="5 seconds")
         .option("checkpointLocation", str(out / "checkpoint")).start())
    print("STREAMING_QUERY_STARTED", q.id, flush=True)
    q.awaitTermination()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
