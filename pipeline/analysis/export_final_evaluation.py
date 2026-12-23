import os
# 从最终预测和标签计算精确率召回率曲线及混淆矩阵，导出工作台使用的 SVG。

import numpy as np
from pathlib import Path
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path(os.environ.get("ADSB_EVAL_DIR", "outputs/final-predict-20261129T145903Z"))
dst = Path("viz/public/operations-assets")

v = np.load(p / "egll_test_vectors.npz")
d = np.load(p / "egll_test_final_predictions.npz")

y = v["label"].astype(bool)

if LEGACY: assert len(y) == 53922
assert np.array_equal(v["window_id"], d["window_id"])

models = [
    ("单尺度 LR", v["lr_base_score"], "#9baab5"),
    ("多尺度 LR", v["lr_multi_score"], "#627fa5"),
    ("质量上下文 LR", v["quality_score"], "#9985b5"),
    ("难负例加权 LR", v["hnm_score"], "#b69a64"),
    ("多尺度 RF", d["rf_score"], "#2786a5"),
    ("选择性检索融合", d["final_score"], "#d77a30")
]

def pr(score):
    order = np.argsort(-score, kind="stable")
    yy = y[order]
    ss = score[order]

    idx = np.r_[
        np.flatnonzero(np.diff(ss) != 0),
        len(ss)-1
    ]

    tp = np.cumsum(yy)[idx]
    recall = tp/y.sum()
    precision = tp/(idx+1)

    ap = np.sum(np.diff(np.r_[0, recall])*precision)

    return np.r_[0, recall], np.r_[1, precision], ap

s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680" viewBox="0 0 1200 680">']

def rect(x,y,w,h,c):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="4"/>')

def text(x,y,t,size=18,color="#203c4b",weight=400,anchor="start"):
    s.append(f'<text x="{x}" y="{y}" font-family="Microsoft YaHei,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{t}</text>')

def line(x1,y1,x2,y2,c="#dce4e8",w=1):
    s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')

rect(0,0,1200,680,"#ffffff")
text(35,43,"EGLL 独立测试集 · 行为识别评价",28,weight=700)
text(35,74,f"{len(np.unique(v['flight'])):,} 个航班 / {len(y):,} 个窗口 / 航班级数据隔离",17,"#677e89")

X,Y,W,H = 85,125,620,460

for a in np.linspace(0,1,6):
    x = X+a*W
    z = Y+(1-a)*H
    line(x,Y,x,Y+H)
    line(X,z,X+W,z)
    text(x,Y+H+25,f"{a:.1f}",14,anchor="middle")
    text(X-12,z+5,f"{a:.1f}",14,anchor="end")

text(X,112,"Precision",17)
text(X+W/2,645,"Recall",18,anchor="middle")

line(X,Y+(1-y.mean())*H,X+W,Y+(1-y.mean())*H,"#c4b6a0",2)

for i,(name,score,color) in enumerate(models):
    r,q,ap = pr(score)

    pts = " ".join(
        f"{X+a*W:.2f},{Y+(1-b)*H:.2f}"
        for a,b in zip(r,q)
    )

    s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{3 if i>=4 else 1.8}"/>')

    line(760,135+i*48,792,135+i*48,color,4)
    text(805,141+i*48,name,17)
    text(1160,141+i*48,f"{ap*100:.2f}%",17,anchor="end")

    print(name, "AP:", round(ap,6))

text(760,440,"正样本占比",16)
text(1160,440,f"{y.mean()*100:.2f}%",17,anchor="end")

text(760,490,"RF → 选择性检索融合",18,weight=700)

for j,(name,key) in enumerate([
    ("RF","rf_prediction"),
    ("检索融合","final_prediction")
]):
    pred = d[key].astype(bool)
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())

    f1 = 2*tp/(2*tp+fp+fn)

    text(760,530+j*40,name,17)
    rect(850,512+j*40,260*f1,23,
         "#2786a5" if j==0 else "#d77a30")
    text(1160,530+j*40,f"{f1*100:.2f}%",17,anchor="end")

    print(name, "TP:",tp,"FP:",fp,"FN:",fn,"TN:",tn,
          "F1:",round(f1,6))

s.append("</svg>")

(dst/"final_pr.svg").write_text(
    "\n".join(s),encoding="utf-8"
)

s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="640" viewBox="0 0 1200 640">']

rect(0,0,1200,640,"#ffffff")
text(35,45,"选择性检索融合 · 错误转移分析",28,weight=700)
text(35,78,"EGLL 独立测试集",17,"#677e89")

results = []

for j,(name,key) in enumerate([
    ("多尺度 RF","rf_prediction"),
    ("选择性检索融合","final_prediction")
]):
    a = d[key].astype(bool)
    counts = [
        int((y&a).sum()),
        int((y&~a).sum()),
        int((~y&a).sum()),
        int((~y&~a).sum())
    ]

    results.append(counts)

    ox = 50+j*600

    text(ox+275,127,name,23,weight=700,anchor="middle")
    text(ox+275,165,"预测类别",16,anchor="middle")
    text(ox+190,196,"盘旋",17,anchor="middle")
    text(ox+370,196,"非盘旋",17,anchor="middle")

    text(ox+20,275,"盘旋",17)
    text(ox+20,405,"非盘旋",17)

    for i,n in enumerate(counts):
        x = ox+105+(i%2)*180
        z = 215+(i//2)*130

        rect(x,z,170,120,
             "#dceeea" if i in [0,3] else "#f5e2cf")

        text(x+85,z+42,["TP","FN","FP","TN"][i],17,anchor="middle")
        text(x+85,z+84,f"{n:,}",32,weight=700,anchor="middle")

a,b = results

text(600,535,
     f"漏检减少 {a[1]-b[1]} 个窗口   |   误报增加 {b[2]-a[2]} 个窗口",
     24,"#203c4b",700,"middle")

text(600,585,
     "检索增强偏向提高召回率，存在误报代价；F1额外提升尚无明确统计显著性。",
     17,"#677e89",400,"middle")

s.append("</svg>")

(dst/"final_confusion.svg").write_text(
    "\n".join(s),encoding="utf-8"
)

print("FINAL_EVALUATION_CHARTS_SUCCESS")
