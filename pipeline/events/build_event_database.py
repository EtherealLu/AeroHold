# 把事件表、采样点和区域驻留记录关联到同一个事件编号，构建供页面查询的 SQLite 库。

import json
import sys
import csv
import sqlite3
import os
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])
src = root / "service-input"
db = root / "egll_events.sqlite"
tmp = root / f"egll_events.{os.getpid()}.tmp"

# 只在新目录建库，用临时文件完成填充和校验，防止查询端读到只写了一半的结果。
if db.exists() or tmp.exists():
    raise FileExistsError("Use a fresh output directory")
summary = json.loads((root / "egll_event_summary.json").read_text(encoding="utf-8"))

con = sqlite3.connect(tmp)
con.execute("PRAGMA foreign_keys=ON")
con.execute("PRAGMA cache_size=-16384")
con.execute("PRAGMA temp_store=FILE")

try:
    con.executescript("""
        CREATE TABLE events (
            event_id TEXT PRIMARY KEY,
            airport TEXT NOT NULL,
            flight TEXT NOT NULL,
            start_s INTEGER NOT NULL,
            end_s_exclusive INTEGER NOT NULL,
            duration_s INTEGER NOT NULL,
            windows INTEGER NOT NULL,
            retrieved_windows INTEGER NOT NULL,
            changed_windows INTEGER NOT NULL,
            mean_score REAL,
            coverage REAL
        );

        CREATE TABLE event_points (
            event_id TEXT NOT NULL REFERENCES events(event_id),
            sample_bin INTEGER NOT NULL,
            point_s INTEGER NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            altitude REAL,
            track REAL,
            groundspeed REAL,
            PRIMARY KEY(event_id, sample_bin)
        ) WITHOUT ROWID;

        CREATE TABLE region_events (
            region_id TEXT NOT NULL,
            event_id TEXT NOT NULL REFERENCES events(event_id),
            observed_seconds INTEGER NOT NULL,
            PRIMARY KEY(region_id, event_id)
        ) WITHOUT ROWID;
    """)

    with open(root / "egll_events.csv") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != summary["events"]:
        raise ValueError("Event count differs from the run summary")
    if LEGACY: assert len(rows) == 14786

    con.executemany("""
        INSERT INTO events VALUES (
            ?,?,?,?,?,?,?,?,?,?,NULL
        )
    """, [
        (
            r["event_id"], r["airport"], r["flight"],
            int(r["start_s"]),
            int(r["end_s_exclusive"]),
            int(r["duration_s"]),
            int(r["windows"]),
            int(r["retrieved_windows"]),
            int(r["changed_windows"]),
            float(r["mean_score"])
        )
        for r in rows
    ])

    total = 0
    if rows:
        import pyarrow.dataset as ds

        quality = ds.dataset(
            src / "event_spatial_quality",
            format="parquet"
        ).to_table(
            columns=["event_id", "coverage"]
        ).to_pylist()

        if len(quality) != len(rows) or {r["event_id"] for r in quality} != {r["event_id"] for r in rows}:
            raise ValueError("Spatial quality and event IDs differ")
        con.executemany(
            "UPDATE events SET coverage=? WHERE event_id=?",
            [(r["coverage"], r["event_id"]) for r in quality]
        )

        cols = [
            "event_id", "sample_bin", "point_s",
            "latitude", "longitude", "altitude",
            "track", "groundspeed"
        ]

        points = ds.dataset(
            src / "event_points",
            format="parquet"
        )

        for batch in points.to_batches(
            columns=cols, batch_size=16384
        ):
            records = [
                tuple(r[c] for c in cols)
                for r in batch.to_pylist()
            ]

            con.executemany(
                "INSERT INTO event_points VALUES (?,?,?,?,?,?,?,?)",
                records
            )

            total += len(records)

        if LEGACY: assert total == 1927670

        cols = [
            "region_id", "event_id", "observed_seconds"
        ]

        for batch in ds.dataset(
            src / "region_events",
            format="parquet"
        ).to_batches(columns=cols, batch_size=16384):

            con.executemany(
                "INSERT INTO region_events VALUES (?,?,?)",
                [
                    tuple(r[c] for c in cols)
                    for r in batch.to_pylist()
                ]
            )

    con.executescript("""
        CREATE INDEX idx_events_start
        ON events(start_s);

        CREATE INDEX idx_events_end
        ON events(end_s_exclusive);

        CREATE INDEX idx_events_duration
        ON events(duration_s);

        CREATE INDEX idx_events_flight
        ON events(flight, start_s);

        CREATE INDEX idx_region_event
        ON region_events(event_id, region_id);

        ANALYZE;
    """)

    def scalar(sql):
        return con.execute(sql).fetchone()[0]

    if scalar("SELECT COUNT(*) FROM events") != len(rows):
        raise ValueError("Event import incomplete")
    if scalar("SELECT COUNT(*) FROM event_points") != total:
        raise ValueError("Point import incomplete")
    if scalar("SELECT COUNT(DISTINCT event_id) FROM event_points") != len(rows):
        raise ValueError("Missing event tracks")
    if scalar("SELECT COUNT(*) FROM events WHERE coverage IS NULL OR coverage < 0 OR coverage > 1.000001"):
        raise ValueError("Missing or invalid coverage")
    if scalar("SELECT COALESCE(SUM(windows), 0) FROM events") != summary["positive_windows"]:
        raise ValueError("Positive window count differs from the run summary")
    if LEGACY:
        assert scalar("SELECT COUNT(DISTINCT region_id) FROM region_events") == 14
        assert summary["positive_windows"] == 49615

    assert scalar("PRAGMA quick_check") == "ok"
    assert con.execute("PRAGMA foreign_key_check").fetchone() is None

    print("Indexed events:", scalar(
        "SELECT COUNT(*) FROM events"
    ))

    print("Indexed trajectory points:", total)

    print("Indexed hotspot regions:", scalar(
        "SELECT COUNT(DISTINCT region_id) FROM region_events"
    ))

    print("Region-event associations:", scalar(
        "SELECT COUNT(*) FROM region_events"
    ))

    print("Database integrity: PASS")

    queries = {
        "Time range": """
            SELECT event_id FROM events
            WHERE start_s BETWEEN 1570608000 AND 1570611600
        """,
        "Duration": """
            SELECT event_id FROM events
            WHERE duration_s >= 1800
        """,
        "Hotspot": """
            SELECT event_id FROM region_events
            WHERE region_id = 'R01'
        """,
        "Trajectory": """
            SELECT * FROM event_points
            WHERE event_id = 'EGLL-000001'
            ORDER BY sample_bin
        """
    }

    for name, sql in queries.items():
        plan = con.execute(
            "EXPLAIN QUERY PLAN " + sql
        ).fetchall()

        print(name + ":", plan[0][-1])

    con.commit()

finally:
    con.close()

tmp.replace(db)

print("Database size MiB:", round(
    db.stat().st_size / 1024**2, 2
))

print("EVENT_DATABASE_SUCCESS")
