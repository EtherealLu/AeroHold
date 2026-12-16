"""Spark Structured Streaming: online holding alerts from ADS-B snapshots.

Each micro-batch reads the new snapshot files, explodes the aircraft list, drops stale
positions, and updates a per-aircraft 12-minute buffer (driver-side state, small: ~100
aircraft). For every aircraft it evaluates the last 6 minutes with the transparent rule
rule: net turn >= 300 deg, consistency >= 0.8, closure >= 0.6, median altitude >= 5000 ft, span >= 5 min and
raises an alert once per aircraft. Alerted segments are candidates for the frozen RF.

Usage: spark-submit --master local[2] stream_detect.py STREAM_DIR OUT_DIR
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

IN, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
EGLL = (51.4700, -0.4543)
BUFFER_S, WINDOW_S, MAX_GAP = 720, 360, 30

schema = StructType([StructField("now", DoubleType()), StructField("ac", ArrayType(StructType([
    StructField("hex", StringType()), StructField("flight", StringType()),
    StructField("lat", DoubleType()), StructField("lon", DoubleType()),
    StructField("track", DoubleType()), StructField("alt_baro", StringType()),
    StructField("gs", DoubleType()), StructField("seen_pos", DoubleType())])))])

state = defaultdict(dict)   # hex -> {t: (lat, lon, track, alt, callsign)}
alerted = {}


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(a))


def evaluate(pts):
    ts = sorted(pts)
    end = ts[-1]
    win = [t for t in ts if t >= end - WINDOW_S]
    signed = absolute = 0.0
    for a, b in zip(win, win[1:]):
        if b - a <= MAX_GAP:
            d = (pts[b][2] - pts[a][2] + 180) % 360 - 180
            signed += d
            absolute += abs(d)
    span = win[-1] - win[0] if len(win) > 1 else 0
    path = sum(km(pts[a][0], pts[a][1], pts[b][0], pts[b][1]) for a, b in zip(win, win[1:]))
    disp = km(pts[win[0]][0], pts[win[0]][1], pts[win[-1]][0], pts[win[-1]][1])
    closure = 1 - disp / path if path > 0 else 0
    alts = sorted(v[3] for t, v in pts.items() if t in set(win) and v[3] is not None)
    alt = alts[len(alts) // 2] if alts else 0
    return abs(signed), (abs(signed) / absolute if absolute else 0), span, len(win), closure, alt


def batch(df, bid):
    t0 = time.time()
    # 微批仅含单机场少量快照，状态由 Driver 按机号维护。扩大覆盖范围时需要改用分布式状态。
    rows = df.collect()
    for r in rows:
        try:
            alt = float(r.alt_baro)
        except (TypeError, ValueError):
            alt = None  # "ground" or missing
        state[r.hex][int(r.t)] = (r.lat, r.lon, r.track, alt, (r.flight or "").strip())
    if not state:
        return
    now = max(max(v) for v in state.values() if v)
    for h in list(state):
        state[h] = {t: v for t, v in state[h].items() if t >= now - BUFFER_S}
        if not state[h]:
            del state[h]
    new = []
    for h, pts in state.items():
        if h in alerted or len(pts) < 10:
            continue
        net, cons, span, n, closure, alt = evaluate(pts)
        last = pts[max(pts)]
        if net >= 300 and cons >= 0.8 and closure >= 0.6 and alt >= 5000 and span >= 300 and km(last[0], last[1], *EGLL) <= 75:
            cs = next((v[4] for v in pts.values() if v[4]), h)
            alerted[h] = {"hex": h, "callsign": cs, "alert_utc": time.strftime("%H:%M:%S", time.gmtime(max(pts))),
                          "net_turn": round(net), "consistency": round(cons, 2), "closure": round(closure, 2), "alt_ft": round(alt), "points": n,
                          "lat": round(last[0], 4), "lon": round(last[1], 4), "batch": bid}
            new.append(alerted[h])
    ms = (time.time() - t0) * 1000
    status = {"batch": bid, "rows": len(rows), "aircraft": len(state), "event_time_utc": time.strftime("%H:%M:%S", time.gmtime(now)),
              "alerts_total": len(alerted), "batch_ms": round(ms, 1)}
    (OUT / "status.json").write_text(json.dumps({**status, "alerts": list(alerted.values())}, ensure_ascii=False))
    with open(OUT / "alerts.jsonl", "a") as f:
        for a in new:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    msg = " ".join(f"{a['callsign']}(net {a['net_turn']}°, cons {a['consistency']})" for a in new)
    print(f"[batch {bid:3d}] event {status['event_time_utc']} UTC | rows {len(rows):4d} | aircraft {len(state):3d} "
          f"| alerts {len(alerted)} {('NEW: ' + msg) if new else ''} | {ms:.0f} ms", flush=True)


spark = SparkSession.builder.appName("ADSB-Streaming-Holding-Alert").config(
    "spark.sql.session.timeZone", "UTC").config("spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
pts = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 6).json(IN)
       .select("now", F.explode("ac").alias("a"))
       .select(F.col("a.hex").alias("hex"), F.col("a.flight").alias("flight"),
               (F.col("now") / 1000 - F.col("a.seen_pos")).cast("long").alias("t"),
               F.col("a.lat").alias("lat"), F.col("a.lon").alias("lon"), F.col("a.track").alias("track"),
               F.col("a.alt_baro").alias("alt_baro"), F.col("a.seen_pos").alias("seen_pos"))
       .where("seen_pos <= 10 AND lat IS NOT NULL AND track IS NOT NULL"))
q = (pts.writeStream.foreachBatch(batch).trigger(processingTime="5 seconds")
     .option("checkpointLocation", str(OUT / "checkpoint")).start())
print("STREAMING_QUERY_STARTED", q.id, flush=True)
q.awaitTermination()
