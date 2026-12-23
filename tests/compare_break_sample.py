# -*- coding: utf-8 -*-
"""同一断点样例下，旧逻辑（原 evaluate，按整个缓冲取窗口）与新逻辑的差异。"""
import importlib.util
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sd", ROOT / "live_api" / "stream_detect.py")
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)

times = [0, 12, 25, 37, 50, 250, 262, 275, 287, 300]
pts = []
for i, t in enumerate(times):
    a = math.radians(i * 40)
    pts.append({"hex": "abc123", "t": t, "lat": 51.47 + 0.02 * math.cos(a),
                "lon": -0.4543 + 0.02 * math.sin(a), "track": (i * 40) % 360,
                "alt": 9000.0, "flight": "TST01"})


def old_evaluate(pts):
    # 原版 stream_detect.evaluate：对整个缓冲按时间排序，取最后 360 s，
    # 只在相邻点间隔 <= 30 s 时累计转角，但路径长度对所有相邻点求和。
    ts = sorted(p["t"] for p in pts)
    by_t = {p["t"]: p for p in pts}
    end = ts[-1]
    win = [t for t in ts if t >= end - 360]
    signed = absolute = 0.0
    for a, b in zip(win, win[1:]):
        if b - a <= 30:
            d = (by_t[b]["track"] - by_t[a]["track"] + 180) % 360 - 180
            signed += d
            absolute += abs(d)
    span = win[-1] - win[0] if len(win) > 1 else 0
    path = sum(sd.km(by_t[a]["lat"], by_t[a]["lon"], by_t[b]["lat"], by_t[b]["lon"])
               for a, b in zip(win, win[1:]))
    disp = sd.km(by_t[win[0]]["lat"], by_t[win[0]]["lon"], by_t[win[-1]]["lat"], by_t[win[-1]]["lon"])
    closure = 1 - disp / path if path > 0 else 0
    return abs(signed), round(closure, 3), span, len(win)


old = old_evaluate(pts)
new_seg = sd.split_segments(sd.sort_points(pts))[-1]
new = sd.window_metrics(new_seg)
print("旧逻辑: net=%.0f closure=%.3f span=%d points=%d -> alert=%s"
      % (old[0], old[1], old[2], old[3], old[0] >= 300 and old[1] >= 0.6 and old[2] >= 300 and old[3] >= 10))
print("新逻辑: net=%.0f closure=%.3f span=%d points=%d -> alert=%s"
      % (new["net_turn"], new["closure"], new["span"], new["points"], sd.is_hold(new)))
print("新逻辑取的是最后一个航段: %s" % [p["t"] for p in new_seg])
