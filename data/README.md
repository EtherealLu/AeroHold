# 数据集说明

本仓库不包含原始航迹数据，原因是第三方许可与体积。下表列出数据来源、许可和获取方式；
复现时按 `RUNBOOK.md` 第二节准备，字段与目录布局在下面给出。

## 一、三类数据

| 数据 | 内容 | 来源 | 许可 |
|---|---|---|---|
| 五机场进场航迹 | 2019-10-01 至 2019-11-30，EGLL / EGLC / EIDW / LFPG / EHAM | 4TU.ResearchData，DOI [10.4121/20411868](https://doi.org/10.4121/20411868) | CC BY-NC-SA 3.0 |
| 6 分钟窗口标签 | 逐窗口的人工盘旋标注 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns)，Olive 等，JOAS 2025，DOI [10.59490/joas.2024.7943](https://doi.org/10.59490/joas.2024.7943) | 以原仓库为准 |
| 实采航迹 | 2026-12-06 与 2026-12-10 两次采集 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) 公开 REST 接口 | ODbL 1.0 |

原始航迹为 Parquet，按机场与月份分目录；标签为逐窗口的 CSV。两者的关联方式是
“呼号 + 时间范围”，关联代码见 `pipeline/prepare_adsb.py`，核对脚本见 `scripts/check_adsb_labels.py`。

## 二、为什么仓库里没有原始数据

1. 4TU 的数据集许可为 CC BY-NC-SA 3.0，转发需保持同一许可并署名，直接放进代码仓库不合适。
2. 全量航迹点 77,679,155 条，Parquet 体积远大于代码本身。
3. adsb.lol 的实采数据受 ODbL 约束，仓库只保留采集脚本，不保存快照。

仓库提供的是**可复现的计算过程**与**已产出的结果**：

- 计算过程：`pipeline/`、`live_api/`、`scripts/`
- 产出结果：`results/` 下的指标 CSV 与 JSON（含最终指标、检索网格、阈值、分桶耗时、跨机场矩阵、bootstrap 结果）

## 三、复现时的目录约定

```
<DATA_ROOT>/
├── egll/2019-10/*.parquet          # 希思罗航迹
├── eglc/2019-10/*.parquet
├── eidw/2019-10/*.parquet
├── lfpg/2019-10/*.parquet
├── eham/2019-10/*.parquet
└── labels/holding_windows.csv      # 窗口标签
```

把 `<DATA_ROOT>` 填进 `RUNBOOK.md` 第二节的命令行参数即可，脚本中的 HDFS 路径需要替换为你自己的运行目录。

## 四、实采数据

不需要预先准备，直接调用公开接口：

```bash
bash live_api/run_live_api.sh collect 30    # 每 5 秒轮询一次，采集 30 分钟
bash live_api/run_live_api.sh process       # 转换 -> HDFS -> Spark 清洗 -> 冻结模型推理
```

采到的原始 JSONL 保存在 `live_api/raw/`，不进入版本库（`.gitignore` 已排除）。
