"""Regression tests for live_api/stream_detect.py.

The tests call the production functions; they fail on the original script because the
detection logic is not importable (the module starts Spark at import time).
Run: python -m unittest tests.test_stream_detect -v
"""
import importlib.util
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "live_api" / "stream_detect.py"


def load_module():
    spec = importlib.util.spec_from_file_location("stream_detect", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def circle(times, hex_="abc123", flight="TST01", step_deg=40, alt=9000.0, radius=0.02, i0=0):
    """Equal-angle circle near EGLL; heading advances step_deg per point."""
    pts = []
    for k, t in enumerate(times):
        i = i0 + k
        ang = math.radians(i * step_deg)
        pts.append({
            "hex": hex_,
            "t": int(t),
            "lat": 51.4700 + radius * math.cos(ang),
            "lon": -0.4543 + radius * math.sin(ang),
            "track": (i * step_deg) % 360,
            "alt": alt,
            "flight": flight,
        })
    return pts


def straight(times, hex_="def456", flight="LIN01"):
    return [{
        "hex": hex_, "t": int(t), "lat": 51.47 + t * 1e-4, "lon": -0.4543,
        "track": 0.0, "alt": 9000.0, "flight": flight,
    } for t in times]


CIRCLE_TIMES = list(range(0, 301, 12))          # 26 points, span 300 s


class TestSegments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_module()

    def test_gap_30_keeps_segment(self):
        segs = self.m.split_segments(self.m.sort_points(circle([0, 12, 25, 37, 50, 80])))
        self.assertEqual(len(segs), 1)          # 50 -> 80 is exactly 30 s

    def test_gap_31_splits(self):
        segs = self.m.split_segments(self.m.sort_points(circle([0, 12, 25, 37, 50, 81])))
        self.assertEqual(len(segs), 2)

    def test_duplicate_and_unordered(self):
        raw = circle([50, 0, 25, 12, 25, 37])
        raw.append(dict(raw[0]))                 # same second duplicate
        pts = self.m.sort_points(raw)
        times = [p["t"] for p in pts]
        self.assertEqual(times, sorted(set(times)))
        self.assertEqual(len(self.m.split_segments(pts)), 1)


class TestAlerts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_module()

    def test_continuous_hold_alerts_once(self):
        d = self.m.Detector()
        new1 = d.feed(circle(CIRCLE_TIMES))
        self.assertEqual(len(new1), 1)
        # keep circling past the first alert; the sliding window must not alert again
        new2 = d.feed(circle([312, 324, 336, 348, 360, 372, 384], i0=26))
        self.assertEqual(new2, [])
        self.assertEqual(len(d.history), 1)

    def test_hold_longer_than_buffer(self):
        d = self.m.Detector()
        for point in circle(range(0, 2401, 12), step_deg=12):
            d.feed([point])
        self.assertEqual([a["window_end"] for a in d.history], [300])
        d.feed(circle(range(2431, 2732, 12), step_deg=12))
        self.assertEqual(len(d.history), 2)

    def test_long_batch_keeps_active_segment(self):
        d = self.m.Detector()
        pts = circle(range(0, 1801, 12), step_deg=12)
        self.assertEqual(len(d.feed(pts[:26])), 1)
        self.assertEqual(d.feed(pts[26:]), [])

    def test_expired_replay_does_not_rewind_clock(self):
        d = self.m.Detector()
        first = circle(CIRCLE_TIMES)
        d.feed(first)
        d.feed([], now=1200)
        self.assertEqual(d.feed(first), [])
        self.assertEqual(d.now, 1200)
        self.assertEqual(len(d.history), 1)

    def test_spark_schema_roundtrip(self):
        try:
            from pyspark.sql.types import StructType
        except ModuleNotFoundError:
            self.skipTest("requires PySpark")
        schema = self.m.snapshot_schema()
        self.assertEqual(StructType.fromJson(schema.jsonValue()), schema)
        self.assertIn("seen_pos", schema["ac"].dataType.elementType.names)

    def test_straight_flight_no_alert(self):
        d = self.m.Detector()
        self.assertEqual(d.feed(straight(list(range(0, 301, 12)))), [])

    def test_200s_break_no_alert(self):
        sample = [0, 12, 25, 37, 50, 250, 262, 275, 287, 300]
        d = self.m.Detector()
        self.assertEqual(d.feed(circle(sample)), [])

    def test_late_points_do_not_retrigger(self):
        d = self.m.Detector()
        full = circle(CIRCLE_TIMES)
        self.assertEqual(len(d.feed(full)), 1)
        late = [p for p in full if p["t"] in (0, 12, 25)]
        self.assertEqual(d.feed(late), [])

    def test_second_flight_hours_later_alerts_again(self):
        d = self.m.Detector()
        self.assertEqual(len(d.feed(circle(CIRCLE_TIMES))), 1)
        t0 = 3 * 3600
        a2 = d.feed(circle(list(range(t0, t0 + 301, 12)), flight="TST02"))
        self.assertEqual(len(a2), 1)
        self.assertEqual(len(d.history), 2)
        self.assertIn("abc123", d.state)

    def test_state_expiry_keeps_history(self):
        d = self.m.Detector()
        d.feed(circle(CIRCLE_TIMES))
        self.assertEqual(len(d.history), 1)
        # a message for another aircraft 20 min later moves the clock past the buffer
        d.feed(straight([2000], hex_="zzz999", flight="ZZZ"))
        self.assertNotIn("abc123", d.state)
        self.assertEqual(len(d.history), 1)

    def test_cross_batch_sliding_window(self):
        d = self.m.Detector()
        times = CIRCLE_TIMES
        all_new = []
        i0 = 0
        for part in (times[:5], times[5:13], times[13:]):
            all_new += d.feed(circle(part, i0=i0))
            i0 += len(part)
        self.assertEqual(len(all_new), 1)
        self.assertEqual(len(d.history), 1)

    def test_batch_boundary_does_not_hide_finished_hold(self):
        first = circle(CIRCLE_TIMES)
        first_point_of_next_segment = circle([340], flight="TST02")
        together = self.m.Detector()
        separate = self.m.Detector()
        for detector in (together, separate):
            self.assertEqual(detector.feed(first[:-1]), [])
        alerts = together.feed(first[-1:] + first_point_of_next_segment)
        self.assertEqual(alerts, separate.feed(first[-1:]))
        self.assertEqual(separate.feed(first_point_of_next_segment), [])
        self.assertEqual([alert["window_end"] for alert in alerts], [300])

    def test_even_number_of_altitudes_uses_median(self):
        points = circle(range(0, 361, 24))
        for i, point in enumerate(points):
            point["alt"] = 4990 if i < len(points) // 2 else 5005
        metrics = self.m.window_metrics(points)
        self.assertEqual(metrics["alt"], 4997.5)
        self.assertFalse(self.m.is_hold(metrics))


if __name__ == "__main__":
    unittest.main()
