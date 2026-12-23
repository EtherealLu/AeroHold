# 提供本地工作台与航迹回放接口，按事件编号关联时间范围、采样点和热点区域。

import os
import csv
import sys
import json
import math
import time
import sqlite3
from pathlib import Path
from contextlib import closing
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlsplit, parse_qs

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/full-egll-20261129T153410Z").resolve()
db = root / "egll_events.sqlite"
public = Path(__file__).resolve().parent / "public"

stream_file = Path(os.environ.get("AEROHOLD_STREAM_DIR", "outputs/stream")) / "status.json"
assets = public / "operations-assets"
stream_archives = public.parent.parent / "results" / "streaming"
airports_file = public.parent / "airports.json"
summary = root / "egll_event_summary.json"
if not summary.is_file():
    if db.is_file() or len(sys.argv) > 1:
        raise SystemExit(f"请将同一次运行生成的 {summary.name} 放到 {root}")
    summary = assets / "summary.json"
if not summary.is_file():
    raise SystemExit("请先完整解压附件资源 ZIP，并从 AeroHold 目录启动服务")
# 历史图表随同一结果批次读取，防止切换批次后仍展示旧统计。
history_assets = assets if summary.parent == assets else root / "operations-assets"

CSV_HISTORY = {"egll_daily", "egll_hour_of_day", "egll_hourly", "egll_duration_histogram"}
JSON_HISTORY = {"spatial_grid", "region_cells", "region_summary", "region_periodic",
                "spatial_hour_of_day", "peak_tracks", "peak_snapshot"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_value(key, value):
    if not value:
        return None
    if key == "interval_min":
        return value
    try:
        return int(value)
    except ValueError:
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except ValueError:
            return value


def airport_config(code, local=False):
    if local and (root / "airport.json").is_file():
        config = read_json(root / "airport.json")
        if config.get("code") != code:
            raise ValueError("机场配置与历史结果不一致")
        return config
    return read_json(airports_file).get(code, {"code": code})

def connect():
    """以只读方式打开随批次提供的 SQLite 事件库。"""
    con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con

def records(cursor):
    return [
        {
            k: None if isinstance(v, float)
            and not math.isfinite(v) else v
            for k, v in dict(row).items()
        }
        for row in cursor
    ]

class Handler(SimpleHTTPRequestHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(public), **kwargs)

    def reply(self, data, status=200):
        body = json.dumps(
            data, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")

        self.send_response(status)
        self.send_header(
            "Content-Type", "application/json; charset=utf-8"
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()

        q = {
            k: v[0]
            for k, v in parse_qs(url.query).items()
        }

        try:
            # 实采快照和已导出的统计图不依赖 SQLite。只有逐事件查询需要连接数据库。
            if url.path == "/api/stream":
                try:
                    payload = read_json(stream_file)
                    file_time = stream_file.stat().st_mtime
                except FileNotFoundError:
                    return self.reply({"state": "waiting", "source": "unknown"})
                now = time.time()
                # 云端状态含发布时间。独立检测脚本的状态用文件更新时间判断新鲜度。
                age = now - (payload.get("published_at") or file_time)
                source = payload.get("source")
                if source == "live":
                    age = max(age, now - (payload.get("event_time") or 0),
                              now - (payload.get("received_at") or 0))
                payload["age_s"] = round(max(0, age), 1)
                is_stale = age > 45 or age < -10
                payload["state"] = "stale" if is_stale else (
                    source if source in ("live", "replay") else "unknown")
                if not source:
                    payload["mode"] = "last" if is_stale else "updating"
                payload.setdefault("airport", airport_config("EGLL"))
                return self.reply(payload)
            if url.path in ("/api/stream/archive", "/api/stream/replay"):
                return self.stream_archive(url.path.rsplit("/", 1)[-1])
            if url.path == "/api/live":
                return self.live()
            if url.path.startswith("/api/history/"):
                return self.history_asset(url.path.removeprefix("/api/history/"))
            if url.path == "/api/summary":
                payload = read_json(summary)
                payload["has_event_db"] = db.is_file()
                payload["history_run"] = root.name if summary.parent == root else None
                return self.reply(payload)

            if not db.is_file():
                if url.path == "/api/regions":
                    region_file = history_assets / "region_summary.json"
                    if not region_file.is_file():
                        return self.reply({"error": "当前结果目录没有热点区域统计"}, 404)
                    regions = read_json(region_file)
                    return self.reply([
                        {"region_id": r["region_id"], "events": r["events"], "seconds": r["observed_seconds"]}
                        for r in sorted(regions, key=lambda r: -r["observed_seconds"])
                    ])
                return self.reply({"error": "查询历史事件需要 egll_events.sqlite"}, 503)

            with closing(connect()) as con:
                if url.path == "/api/events":
                    self.events(con, q)

                elif url.path == "/api/event":
                    self.event(con, q)

                elif url.path == "/api/regions":
                    self.reply(records(con.execute("""
                        SELECT region_id,
                               COUNT(*) AS events,
                               SUM(observed_seconds) AS seconds
                        FROM region_events
                        GROUP BY region_id
                        ORDER BY seconds DESC
                    """)))

                else:
                    self.reply({"error": "Not found"}, 404)

        except ValueError as e:
            self.reply({"error": str(e)}, 400)

        except Exception as e:
            print(type(e).__name__, str(e), flush=True)
            self.reply({"error": "Internal server error"}, 500)

    def history_asset(self, name):
        if name == "airport":
            code = read_json(summary).get("airport")
            return self.reply(airport_config(code, local=summary.parent == root))
        if name in CSV_HISTORY:
            csv_file = root / f"{name}.csv"
            if csv_file.is_file():
                with csv_file.open(encoding="utf-8-sig", newline="") as stream:
                    return self.reply([
                        {key: csv_value(key, value) for key, value in row.items()}
                        for row in csv.DictReader(stream)
                    ])
        if name in CSV_HISTORY | JSON_HISTORY:
            file = history_assets / f"{name}.json"
            if file.is_file():
                return self.reply(read_json(file))
            return self.reply({"error": f"当前结果目录尚未导出 {name}"}, 404)
        return self.reply({"error": "未知的历史结果"}, 404)

    def stream_archive(self, kind):
        filename = {"archive": "online.json", "replay": "replay.json"}[kind]
        path = stream_archives / filename
        if not path.is_file():
            return self.reply({"error": "暂无该流式留档"}, 404)
        payload = read_json(path)
        payload["mode"] = "archived-online" if kind == "archive" else "recorded"
        payload.setdefault("airport", airport_config("EGLL"))
        return self.reply(payload)

    def live(self):
        path = public / "operations-assets" / "live_candidates.json"

        if not path.is_file():
            return self.reply({"error": "no live snapshot"}, 404)

        payload = json.loads(path.read_text(encoding="utf-8"))
        updated = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime)
        )

        payload.setdefault("summary", {})
        payload["source"] = "adsb.lol"
        payload.setdefault("airport", airport_config("EGLL"))
        payload["updated_at"] = updated
        payload["poll_seconds"] = 60
        self.reply(payload)

    def events(self, con, q):
        clauses = ["1=1"]
        args = []

        for field, condition in [
            ("start", "e.end_s_exclusive > ?"),
            ("end", "e.start_s < ?"),
            ("min_duration", "e.duration_s >= ?"),
            ("max_duration", "e.duration_s <= ?")
        ]:
            if field in q:
                clauses.append(condition)
                args.append(int(q[field]))

        if "flight" in q:
            clauses.append("e.flight = ?")
            args.append(q["flight"])

        if "region" in q:
            clauses.append("""
                EXISTS (
                    SELECT 1 FROM region_events r
                    WHERE r.event_id = e.event_id
                    AND r.region_id = ?
                )
            """)
            args.append(q["region"])

        limit = max(1, min(200, int(q.get("limit", 50))))
        offset = max(0, int(q.get("offset", 0)))

        order = {
            "time": "e.start_s DESC, e.event_id",
            "duration": "e.duration_s DESC, e.event_id"
        }.get(q.get("sort", "time"), "e.start_s DESC, e.event_id")

        where = " AND ".join(clauses)

        total = con.execute(
            "SELECT COUNT(*) FROM events e WHERE " + where,
            args
        ).fetchone()[0]

        rows = records(con.execute(
            "SELECT e.* FROM events e WHERE " + where
            + " ORDER BY " + order + " LIMIT ? OFFSET ?",
            args + [limit, offset]
        ))

        self.reply({
            "total": total,
            "limit": limit,
            "offset": offset,
            "events": rows
        })

    def event(self, con, q):
        event_id = q.get("id", "")

        event = records(con.execute(
            "SELECT * FROM events WHERE event_id = ?",
            (event_id,)
        ))

        if not event:
            return self.reply({"error": "Event not found"}, 404)

        points = records(con.execute("""
            SELECT point_s, latitude, longitude,
                   altitude, track, groundspeed
            FROM event_points
            WHERE event_id = ?
            ORDER BY sample_bin
        """, (event_id,)))

        regions = records(con.execute("""
            SELECT region_id, observed_seconds
            FROM region_events
            WHERE event_id = ?
            ORDER BY observed_seconds DESC
        """, (event_id,)))

        self.reply({
            "event": event[0],
            "points": points,
            "regions": regions
        })

port = int(sys.argv[2]) if len(sys.argv) > 2 else 8766

server = ThreadingHTTPServer(
    ("127.0.0.1", port), Handler
)

print("Database:", db if db.is_file() else "using exported charts and peak tracks", flush=True)
print("Service port:", server.server_port, flush=True)
print("AEROHOLD_SERVICE_READY", flush=True)

server.serve_forever()
