"""数据关卡：xoolive/holding_patterns 的现成盘旋标注能否对上 4TU 进场航迹。

两边的 flight_id 编号方式不同（直接按字符串只对上 7.9%），
改用"呼号 + 标注窗口落在航迹时间范围内"来关联。

用法：python check_adsb_labels.py <hp_labels.parquet.gz> <EGLC_dataset.parquet.gz>
注意：两个 .parquet.gz 文件其实是未压缩的 parquet，直接用 pandas/pyarrow 读，不要 gunzip。
"""
import sys

import pandas as pd

labels_path, traj_path = sys.argv[1:3]
L = pd.read_parquet(labels_path)
print("各机场标注概况：")
print(L.groupby("airport").agg(windows=("hp", "size"), hp_windows=("hp", "sum"),
                               flights=("flight_id", "nunique")).to_string())

trk = pd.read_parquet(traj_path)
lab = L[L.airport == "eglc"]
lf = lab.groupby("flight_id").agg(start=("start", "min"), stop=("stop", "max"), hp=("hp", "any")).reset_index()
lf["callsign"] = lf.flight_id.str.rsplit("_", n=1).str[0]
tf = (trk.groupby("flight_id")
      .agg(callsign=("callsign", "first"), tmin=("timestamp", "min"), tmax=("timestamp", "max"))
      .reset_index().rename(columns={"flight_id": "traj_id"}))

print("按 flight_id 字符串直接匹配的比例：", round(lf.flight_id.isin(set(tf.traj_id)).mean(), 4))
j = lf.merge(tf, on="callsign")
j = j[(j.start >= j.tmin - pd.Timedelta("2min")) & (j.stop <= j.tmax + pd.Timedelta("2min"))]
cnt = j.groupby("flight_id").size()
print(f"EGLC 标注航班 {len(lf)}：唯一匹配 {(cnt == 1).sum()}，多重匹配 {(cnt > 1).sum()}，"
      f"未匹配 {len(lf) - len(cnt)}；含盘旋航班 {lf.hp.sum()}，其中匹配 "
      f"{lf[lf.hp].flight_id.isin(cnt[cnt == 1].index).sum()}")
print(f"EGLC 航迹点 {len(trk)}，航班 {trk.flight_id.nunique()}，覆盖 {trk.timestamp.dt.date.nunique()} 天")
