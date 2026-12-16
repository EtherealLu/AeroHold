# 提供本地工作台与航迹回放接口，按事件编号关联时间范围、采样点和热点区域。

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

assets = public / "operations-assets"
summary = root / "egll_event_summary.json"
if not db.is_file():
    summary = assets / "summary.json"
elif not summary.is_file():
    raise SystemExit(f"请将同一次运行生成的 {summary.name} 放到 {db.parent}")

def connect():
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
            if url.path == "/api/live":
                return self.live()
            if url.path == "/api/summary":
                payload = json.loads(summary.read_text(encoding="utf-8"))
                payload["has_event_db"] = db.is_file()
                return self.reply(payload)

            if not db.is_file():
                if url.path == "/api/regions":
                    regions = json.loads((assets / "region_summary.json").read_text(encoding="utf-8"))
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
print("Service port:", port, flush=True)
print("AEROHOLD_SERVICE_READY", flush=True)

server.serve_forever()
