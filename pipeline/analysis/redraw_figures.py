import os
# 从已保存的预测与检索网格结果重绘曲线，避免为了调整图表样式重复训练模型。

import csv
import math
import shutil
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import xml.etree.ElementTree as ET
from pathlib import Path
from html import escape
from datetime import datetime
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

OUT = Path("viz/public/operations-assets")
BACKUP = Path("viz/backups/figures-" + datetime.now().strftime("%Y%m%dT%H%M%S"))
BACKUP.mkdir(parents=True, exist_ok=True)

INK = "#263746"
GRID = "#e2e7eb"
BLUE = "#376e9c"
TEAL = "#26847f"
ORANGE = "#bc763d"
GREY = "#9aa7b2"

class Figure:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="white"/>'
        ]

    def text(self,x,y,t,size=15,anchor="start",color=INK,bold=False,rotate=None):
        transform = "" if rotate is None else f' transform="rotate({rotate} {x} {y})"'
        self.s.append(
            f'<text x="{x}" y="{y}" font-family="Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{600 if bold else 400}"{transform}>{escape(str(t))}</text>'
        )

    def line(self,x,y,a,b,color=INK,width=1,dash=""):
        self.s.append(
            f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def rect(self,x,y,w,h,color):
        self.s.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>'
        )

    def dot(self,x,y,r,color,stroke="none"):
        self.s.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="1.5"/>'
        )

    def path(self,x,y,color,width=2,dash=""):
        pts = " ".join(f"{a:.2f},{b:.2f}" for a,b in zip(x,y))
        self.s.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def axes(self,X,Y,W,H,xlim,ylim,xticks,yticks,xlabel,ylabel):
        def fx(v):
            return X+(v-xlim[0])/(xlim[1]-xlim[0])*W
        def fy(v):
            return Y+H-(v-ylim[0])/(ylim[1]-ylim[0])*H

        for v in yticks:
            self.line(X,fy(v),X+W,fy(v),GRID)
            self.text(X-12,fy(v)+5,f"{v:g}",13,"end")
        for v in xticks:
            self.line(fx(v),Y+H,fx(v),Y+H+5)
            self.text(fx(v),Y+H+24,f"{v:g}",13,"middle")

        self.line(X,Y,X,Y+H)
        self.line(X,Y+H,X+W,Y+H)
        self.text(X+W/2,Y+H+57,xlabel,16,"middle")
        self.text(X-58,Y+H/2,ylabel,16,"middle",rotate=-90)

        return fx,fy

    def save(self,name):
        path = OUT/name
        data = "\n".join(self.s+["</svg>"])
        ET.fromstring(data)
        if path.exists():
            shutil.copy2(path,BACKUP/name)
        path.write_text(data,encoding="utf-8")
        print("Saved:",name)


r = Path("outputs/retrieval-egll-20261129T143237Z")
rows = list(csv.DictReader((r/"retrieval_grid.csv").open()))
summary = {
    x["model"]:x
    for x in csv.DictReader((r/"retrieval_summary.csv").open())
}

a = sorted([
    x for x in rows
    if x["model"] == "RF-KNN-Adaptive"
    and int(x["k"]) == 15
    and float(x["alpha"]) == .75
],key=lambda x:int(x["queries"]))

assert a

N = 32375
q = np.array([int(x["queries"])/N*100 for x in a])
f = np.array([float(x["f1"])*100 for x in a])

base = float(summary["RF-Multi"]["f1"])*100
full = float(summary["RF-KNN-All"]["f1"])*100
knn = float(summary["KNN-Fallback"]["f1"])*100

low = math.floor(min(base,full,knn,*f)*5)/5-.2
high = math.ceil(max(base,full,knn,*f)*5)/5+.2

g = Figure(1040,620)
g.text(520,37,"EGLL 验证集",20,"middle",bold=True)

x,y = g.axes(
    95,70,890,435,(0,100),(low,high),
    range(0,101,20),
    np.round(np.arange(low,high+.01,.2),1),
    "完整特征窗口的检索比例 (%)","F1-score (%)"
)

g.line(x(0),y(base),x(100),y(base),GREY,1.6,"6 4")
g.path(x(q),y(f),BLUE,2.2)

for row,u,v in zip(a,q,f):
    g.dot(x(u),y(v),4.5,BLUE)
    if int(row["queries"]) == 4218:
        g.dot(x(u),y(v),8,"none",ORANGE)
    g.text(x(u),y(v)-13,f'{float(row["radius"]):g}',12,"middle",BLUE)

g.dot(x(100),y(full),5.5,TEAL)
g.dot(x(100),y(knn),5,"white",ORANGE)

g.rect(660,315,280,135,"white")
for i,(name,c,dash) in enumerate([
    ("RF",GREY,"6 4"),
    ("选择性融合",BLUE,""),
    ("全量融合",TEAL,""),
    ("KNN 优先，RF 兜底",ORANGE,"")
]):
    yy = 335+i*30
    g.line(677,yy,711,yy,c,2,dash)
    g.dot(694,yy,3.5,c)
    g.text(722,yy+5,name,14)

g.save("retrieval_budget.svg")


p = Path("outputs/final-predict-20261129T145903Z")
v = np.load(p/"egll_test_vectors.npz")
d = np.load(p/"egll_test_final_predictions.npz")
ytrue = v["label"].astype(bool)

assert np.array_equal(v["window_id"],d["window_id"])

models = [
    ("单尺度 LR",v["lr_base_score"],"#8998aa","5 3"),
    ("多尺度 LR",v["lr_multi_score"],"#687fba",""),
    ("质量上下文 LR",v["quality_score"],"#9779ab","4 2"),
    ("难负例加权 LR",v["hnm_score"],"#ae9369",""),
    ("多尺度 RF",d["rf_score"],BLUE,""),
    ("选择性融合",d["final_score"],TEAL,"")
]

def pr(score):
    ix = np.argsort(-score,kind="stable")
    score = score[ix]
    z = ytrue[ix]
    ids = np.r_[np.flatnonzero(np.diff(score)!=0),len(score)-1]
    tp = np.cumsum(z)[ids]
    recall = tp/ytrue.sum()
    precision = tp/(ids+1)
    ap = np.sum(np.diff(np.r_[0,recall])*precision)
    return np.r_[0,recall],np.r_[1,precision],ap

g = Figure(1100,650)
g.text(550,37,"EGLL 独立测试集",20,"middle",bold=True)

x,y = g.axes(
    95,75,640,475,(0,1),(0,1),
    np.linspace(0,1,6),np.linspace(0,1,6),
    "Recall","Precision"
)

g.line(x(0),y(ytrue.mean()),x(1),y(ytrue.mean()),GREY,1.5,"5 4")

g.text(790,103,"模型",15,bold=True)
g.text(1060,103,"AP",15,"end",bold=True)

for i,(name,score,c,dash) in enumerate(models):
    recall,precision,ap = pr(score)
    g.path(x(recall),y(precision),c,2.1,dash)
    yy = 150+i*46
    g.line(770,yy,804,yy,c,2.5,dash)
    g.text(817,yy+5,name,15)
    g.text(1060,yy+5,f"{ap:.4f}",15,"end")

g.line(770,443,804,443,GREY,1.5,"5 4")
g.text(817,448,"随机基线",15)
g.text(1060,448,f"{ytrue.mean():.4f}",15,"end")

g.save("final_pr.svg")


g = Figure(1080,540)
g.text(540,35,"EGLL 独立测试集",20,"middle",bold=True)

for j,(name,key) in enumerate([
    ("(a) 多尺度 RF","rf_prediction"),
    ("(b) 选择性融合","final_prediction")
]):
    pred = d[key].astype(bool)

    m = np.array([
        [(ytrue&pred).sum(),(ytrue&~pred).sum()],
        [(~ytrue&pred).sum(),(~ytrue&~pred).sum()]
    ])

    rate = m/m.sum(axis=1,keepdims=True)
    ox = 115+j*530
    oy = 105
    cell = 165

    g.text(ox+cell,70,name,18,"middle",bold=True)

    for i,label in enumerate(["盘旋","非盘旋"]):
        g.text(ox+(i+.5)*cell,oy-12,label,15,"middle")
        g.text(ox-14,oy+(i+.5)*cell,label,15,"end")

    g.text(ox+cell,oy+2*cell+47,"预测类别",16,"middle")
    g.text(ox-82,oy+cell,"参考类别",16,"middle",rotate=-90)

    for i in range(2):
        for k in range(2):
            t = rate[i,k]
            rgb = [
                round(245*(1-t)+36*t),
                round(249*(1-t)+104*t),
                round(251*(1-t)+153*t)
            ]
            color = "#"+"".join(f"{c:02x}" for c in rgb)
            a,b = ox+k*cell,oy+i*cell

            g.rect(a,b,cell-2,cell-2,color)
            ink = "white" if t>.65 else INK
            g.text(a+cell/2,b+70,f"{m[i,k]:,}",29,"middle",ink,True)
            g.text(a+cell/2,b+105,f"{t*100:.2f}%",16,"middle",ink)

g.save("final_confusion.svg")


p = Path("outputs/eham-infer-20261203T062637Z")

points = ds.dataset(
    p/"points",format="parquet"
).to_table(columns=[
    "trajectory_id","timestamp","latitude","longitude"
]).to_pandas()

if LEGACY: assert len(points) == 281255

points["t"] = pd.to_datetime(
    points.timestamp,utc=True
).to_numpy(dtype="datetime64[s]").astype("int64")

events = pd.read_csv(p/"candidate_events.csv")
old = set(events[events.method=="RF-Multi"].flight)

events = events[
    events.method=="RF-KNN-Adaptive"
].sort_values("duration_min",ascending=False)

assert len(events) == 13

g = Figure(1500,830)
g.text(35,34,"EHAM",22,bold=True)

for j,(name,color,dash) in enumerate([
    ("观测航迹",GREY,""),
    ("候选等待区间",BLUE,""),
    ("检索后新增航班的候选区间",ORANGE,"")
]):
    a = 460+j*285
    g.line(a,29,a+33,29,color,2.8,dash)
    g.text(a+42,34,name,14)

def nice_step(span):
    target = span/3
    power = 10**math.floor(math.log10(max(target,.01)))
    return min([power,2*power,5*power,10*power],
               key=lambda z:abs(z-target))

for i,e in enumerate(events.itertuples()):
    ox = 25+(i%5)*295
    oy = 62+(i//5)*250

    z = points[
        points.trajectory_id==e.flight
    ].sort_values("t")

    t = z.t.to_numpy()
    lat = z.latitude.to_numpy()
    lon = z.longitude.to_numpy()

    xx = (lon-lon[0])*111.195*np.cos(np.radians(lat.mean()))
    yy = (lat-lat[0])*111.195

    active = (t>=e.start_s)&(t<e.end_s_exclusive)
    assert active.any()

    g.text(ox+140,oy+18,
           f"({chr(97+i)}) {e.flight}",14,"middle",bold=True)
    g.text(ox+140,oy+36,
           f"{e.duration_min:.2f} min",12,"middle")

    X,Y,W,H = ox+42,oy+48,225,156
    scale = min(
        W/max(np.ptp(xx)*1.16,1),
        H/max(np.ptp(yy)*1.16,1)
    )

    cx = (xx.min()+xx.max())/2
    cy = (yy.min()+yy.max())/2
    xmin,xmax = cx-W/(2*scale),cx+W/(2*scale)
    ymin,ymax = cy-H/(2*scale),cy+H/(2*scale)

    def fx(a):
        return X+(a-xmin)*scale
    def fy(a):
        return Y+H-(a-ymin)*scale

    step = nice_step(max(xmax-xmin,ymax-ymin))

    for a in np.arange(math.ceil(xmin/step)*step,xmax,step):
        g.line(fx(a),Y,fx(a),Y+H,GRID)
        g.text(fx(a),Y+H+15,f"{a:g}",10,"middle")

    for a in np.arange(math.ceil(ymin/step)*step,ymax,step):
        g.line(X,fy(a),X+W,fy(a),GRID)
        g.text(X-6,fy(a)+4,f"{a:g}",10,"end")

    g.line(X,Y,X,Y+H)
    g.line(X,Y+H,X+W,Y+H)

    g.text(X+W/2,Y+H+30,"E (km)",11,"middle")
    g.text(X-30,Y+H/2,"N (km)",11,"middle",rotate=-90)

    px,py = fx(xx),fy(yy)

    for j in range(1,len(t)):
        if t[j]-t[j-1]<=15:
            g.line(px[j-1],py[j-1],px[j],py[j],GREY,1.2)

    color = ORANGE if e.flight not in old else BLUE

    for j in range(1,len(t)):
        if active[j-1] and active[j] and t[j]-t[j-1]<=15:
            g.line(px[j-1],py[j-1],px[j],py[j],color,2.5)

g.save("eham_trajectories.svg")

print("Backup:",BACKUP)
print("FIGURES_REDRAW_SUCCESS")
