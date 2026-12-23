import os
# 从候选事件提取阿姆斯特丹航迹，导出核查表和轨迹图，供人工检查盘旋形态。

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pathlib import Path
from html import escape
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path("outputs/eham-infer-20261203T062637Z")

points = ds.dataset(
    p / "points", format="parquet"
).to_table(columns=[
    "trajectory_id", "timestamp", "latitude", "longitude"
]).to_pandas()

if LEGACY: assert len(points) == 281255

points["t"] = pd.to_datetime(
    points.timestamp, utc=True
).to_numpy(dtype="datetime64[s]").astype("int64")

events = pd.read_csv(p / "candidate_events.csv")
old = set(events[events.method == "RF-Multi"].flight)

events = events[
    events.method == "RF-KNN-Adaptive"
].sort_values("duration_min", ascending=False)

assert len(events) == 13

W, H = 1440, 1160

s = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    '<rect width="1440" height="1160" fill="#edf2f4"/>'
]

def text(x,y,t,size=15,color="#23404f",weight=400):
    s.append(
        f'<text x="{x}" y="{y}" font-family="Microsoft YaHei,Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(t))}</text>'
    )

text(28,40,"EHAM 无标签航迹候选等待事件核查",28,weight=700)
text(28,70,"554 flights / 3,532 windows / 13 candidate events / No reference labels",17)
text(28,96,"灰色：完整观测航迹    橙色：预测等待区间    绿色 / 红色：事件首末采样点    NEW：检索后新增航班",15)

records = []

for i,e in enumerate(events.itertuples()):
    g = points[
        points.trajectory_id == e.flight
    ].sort_values("t")

    t = g.t.to_numpy()
    lat = g.latitude.to_numpy()
    lon = g.longitude.to_numpy()

    active = (
        (t >= e.start_s)
        & (t < e.end_s_exclusive)
    )

    assert active.any()

    x = (lon-lon.mean())*111.195*np.cos(
        np.radians(lat.mean())
    )
    y = (lat-lat.mean())*111.195

    ox = 20+(i%4)*355
    oy = 112+(i//4)*258

    s.append(
        f'<rect x="{ox}" y="{oy}" width="340" height="246" rx="5" fill="white" stroke="#d2dee3"/>'
    )

    text(ox+12,oy+24,
         f"{i+1:02d}  {e.flight}",17,weight=700)

    text(ox+12,oy+46,
         f"{e.duration_min:.2f} min  |  Score {e.mean_score:.3f}",14)

    if e.flight not in old:
        text(ox+285,oy+24,"NEW",14,"#c66b28",700)

    scale = min(
        295/max(np.ptp(x),1),
        150/max(np.ptp(y),1)
    )

    px = ox+170+(x-(x.min()+x.max())/2)*scale
    py = oy+137-(y-(y.min()+y.max())/2)*scale

    for j in range(1,len(t)):
        if t[j]-t[j-1] > 15:
            continue

        s.append(
            f'<line x1="{px[j-1]:.2f}" y1="{py[j-1]:.2f}" x2="{px[j]:.2f}" y2="{py[j]:.2f}" stroke="#9aadb7" stroke-width="1.3" stroke-linecap="round"/>'
        )

    for j in range(1,len(t)):
        if t[j]-t[j-1] > 15:
            continue
        if active[j-1] and active[j]:
            s.append(
                f'<line x1="{px[j-1]:.2f}" y1="{py[j-1]:.2f}" x2="{px[j]:.2f}" y2="{py[j]:.2f}" stroke="#e47d31" stroke-width="2.8" stroke-linecap="round"/>'
            )

    idx = np.flatnonzero(active)

    for j,c in [(idx[0],"#16877b"),(idx[-1],"#c64d42")]:
        s.append(
            f'<circle cx="{px[j]:.2f}" cy="{py[j]:.2f}" r="4" fill="{c}"/>'
        )

    bar = 5*scale
    s.append(
        f'<line x1="{ox+15}" x2="{ox+15+bar}" y1="{oy+217}" y2="{oy+217}" stroke="#435d6b" stroke-width="2"/>'
    )

    text(ox+15,oy+211,"5 km",10)
    text(ox+12,oy+237,e.start_utc+" UTC",12)

    records.append({
        "flight":e.flight,
        "duration_min":e.duration_min,
        "event_points":int(active.sum()),
        "new_flight":e.flight not in old,
        "max_gap_s":int(np.diff(t[active]).max())
                    if active.sum()>1 else 0
    })

s.append("</svg>")

dst = Path("viz/public/operations-assets/eham_trajectories.svg")
dst.write_text("\n".join(s),encoding="utf-8")

pd.DataFrame(records).to_csv(
    p / "candidate_review.csv",index=False
)

print(pd.DataFrame(records).to_string(index=False))
print("EHAM_TRAJECTORY_REVIEW_SUCCESS")
