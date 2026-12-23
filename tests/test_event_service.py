"""用临时的两条合成事件验证建库、筛选和轨迹查询。"""
import json
import os
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def run_script(script, folder):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / "events" / script), str(folder)],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "ADSB_LEGACY_CHECKS": "0", "PYTHONUTF8": "1"},
        encoding="utf-8",
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)


def make_run(folder):
    t = 1570608000
    np.savez(folder / "full_final_predictions.npz",
             flight=["A", "A", "B", "C"], base_lo=np.array([0, 120, 800, 1300]) + t,
             base_hi=np.array([359, 479, 1159, 1659]) + t,
             rf_prediction=[1, 1, 1, 0], final_prediction=[1, 1, 1, 0],
             final_score=[0.8, 0.9, 0.8, 0.1], active_index=[1])
    run_script("mine_egll_events.py", folder)
    ids = ["EGLL-000001", "EGLL-000002"]
    tables = {
        "event_spatial_quality": dict(event_id=ids, coverage=[0.9, 0.8]),
        "event_points": dict(event_id=ids, sample_bin=[0, 0], point_s=[t, t + 800],
                             latitude=[51.47, 51.48], longitude=[-0.4, -0.5],
                             altitude=[9000, 9000], track=[0, 90], groundspeed=[190, 200]),
        "region_events": dict(region_id=["R01"], event_id=ids[:1], observed_seconds=[10]),
    }
    for name, columns in tables.items():
        dest = folder / "service-input" / name
        dest.mkdir(parents=True)
        pq.write_table(pa.table(columns), dest / "part.parquet")


@contextmanager
def service(folder):
    cmd = [sys.executable, str(ROOT / "viz/serve_aerohold.py"), str(folder), "0"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"}) as server:
        try:
            first = server.stdout.readline()
            port = int(server.stdout.readline().split()[-1])
            if server.stdout.readline().strip() != "AEROHOLD_SERVICE_READY":
                raise RuntimeError(first)

            def request(path):
                try:
                    with urlopen(f"http://127.0.0.1:{port}/api/{path}", timeout=5) as response:
                        return response.status, json.load(response)
                except HTTPError as exc:
                    with exc:
                        return exc.code, json.load(exc)

            yield request
        finally:
            server.terminate()
            server.wait(timeout=5)


class TestService(unittest.TestCase):
    def test_zero_candidates_are_a_valid_result(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "full_final_predictions.npz",
                     flight=["A"], base_lo=[1570608000], base_hi=[1570608359],
                     rf_prediction=[0], final_prediction=[0], final_score=[0.1], active_index=[])
            run_script("mine_egll_events.py", folder)
            run_script("build_event_database.py", folder)
            with service(folder) as get:
                summary = get("summary")[1]
                self.assertEqual((summary["windows"], summary["events"]), (1, 0))
                self.assertEqual(get("events")[1]["events"], [])

    def test_missing_database(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "egll_event_summary.json").write_text('{"airport":"EGLL","events":0}', encoding="utf-8")
            with service(folder) as get:
                self.assertFalse(get("summary")[1]["has_event_db"])
                self.assertEqual(get("events")[0], 503)
                self.assertEqual(get("regions")[0], 404)
                self.assertEqual(get("history/egll_daily")[0], 404)
                self.assertEqual(get("live")[0], 200)

    def test_event_query(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            make_run(folder)
            run_script("build_event_database.py", folder)
            with service(folder) as get:
                summary = get("summary")[1]
                self.assertTrue(summary["has_event_db"])
                self.assertEqual((summary["windows"], summary["events"]), (4, 2))
                self.assertEqual(get("events")[1]["total"], 2)
                self.assertEqual(get("events?flight=A&region=R01&min_duration=420")[1]["total"], 1)
                self.assertEqual(get("events?flight=B&region=R01")[1]["events"], [])
                self.assertEqual(get("events?start=1570608480&end=1570608800")[1]["total"], 0)
                self.assertEqual(get("event?id=EGLL-000001")[1]["points"][0]["altitude"], 9000)
                self.assertEqual(get("event?id=missing")[0], 404)
                self.assertEqual(get("events?start=invalid")[0], 400)

    def test_inconsistent_summary_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            make_run(folder)
            (folder / "egll_event_summary.json").write_text('{"events": 2, "positive_windows": 4}')
            with self.assertRaisesRegex(RuntimeError, "Positive window count"):
                run_script("build_event_database.py", folder)
            self.assertFalse((folder / "egll_events.sqlite").exists())
