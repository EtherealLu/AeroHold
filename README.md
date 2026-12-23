# AeroHold：基于 Hadoop 与 Spark 的机场空中等待识别与时空分析

《大数据架构与技术》课程项目（重庆大学，2026 秋）  
AeroHold 小组（第 12 组）：鲁欣彤、曹雨

从 ADS-B 进近航迹中识别飞机的空中等待盘旋，把窗口预测合并成连续等待事件，再统计机场的等待时长、热点区域和并发。

## 查看方式

提交包含程序 ZIP 和附件资源 ZIP。把两个 ZIP 解压到同一个父目录，合并成 `AeroHold/` 后，在目录里执行：

```bash
python viz/serve_aerohold.py
```

打开 <http://127.0.0.1:8766/>，顶部可切换历史回放、API 采集、流式检测和分析工作台。页面只需 Python 3；地图底图需要联网。若 8766 被占用：

```bash
python viz/serve_aerohold.py outputs/full-egll-20261129T153410Z 8876
```

GitHub 仓库与附件资源 ZIP 的区别主要是大文件：`outputs/`（SQLite 事件库、事件批次等）、`media/`（截图）和完整五机场数据只放在附件资源 ZIP 中；仓库里保留代码、说明、小样本、展示资源和最终结果表。提交包内的 `data/` 已经放齐五个机场的完整航迹和标签，可以直接使用。

## 目录

```text
AeroHold/
├─ README.md                      唯一说明
├─ LICENSE
├─ requirements.txt               分析环境（Spark 侧）
├─ requirements-viz.txt           可视化与数据转换环境
├─ verify.py                      清单校验
├─ MANIFEST-program.sha256        程序文件校验
├─ MANIFEST-attachments.sha256    附件文件校验（仅附件包）
├─ data/                          标签、EGLL 样本、SHA256SUMS
├─ pipeline/                      离线流水线（ingest / features / models / events / analysis）
├─ mapreduce/                     Hadoop Streaming 标签计数算例
├─ live_api/                      API 采集、清洗、推理与 Structured Streaming
├─ scripts/                       spark-submit 启动脚本；distributed 下是双节点计数与训练脚本
├─ tests/                         单元测试
├─ viz/                           本地服务、大屏、工作台
├─ results/
│  ├─ evaluation/                 答辩 PPT 使用的最终模型评价结果（最终文件）
│  ├─ distributed/                双节点计数与训练的最终汇总
│  └─ streaming/                  在线实采留档与离线回放
├─ outputs/                       大屏数据产物（仅附件包）
└─ media/                         截图（仅附件包）
```

`results/evaluation/` 与答辩 PPT 中的评价结果一致，模型阈值沿用答辩版本；文件已按类型压平到同一目录，方便老师按 PPT 核对。`results/distributed/` 只放最终双节点运行的汇总表，不包含过程日志。

## 结果

EGLL 独立测试集（按航班隔离）：

| 方法 | F1 | AP |
|---|---:|---:|
| 规则法 | 0.762 | — |
| LR 单尺度 | 0.819 | 0.878 |
| LR 多尺度 | 0.830 | 0.903 |
| RF 多尺度 | 0.853 | 0.930 |
| RF + 选择性检索 | 0.857 | 0.931 |

- 模型评价的各项明细在 `results/evaluation/`：`final_metrics.csv`、`validation_metrics.csv`、`thresholds.json`、检索/迁移/随机预算等。
- 平台的批处理运行在 2 台 ECS 上：HDFS 为 1 个 NameNode 加 2 个 DataNode（输入副本数 2），Spark 为 1 个 Master 加 2 个 Worker（master、slave01）。双节点计数最终结果：8 组、共 784,177 行；Stage 0 为 master 3 个 / slave01 5 个 Map 任务，Stage 1 两台各 1 个任务。双节点训练的两个模型各自跑满 8 个阶段，训练分区两主机各 176,810 / 176,812 行。汇总见 `results/distributed/`。
- 流式检测用 Spark Structured Streaming，运行在 `local[2]`（master 本机两线程）；规则检测器只保留 12 分钟状态，是单机流式，不是双节点分布式计算。冻结 RF 离线推理与双节点训练是两个环节，页面已明确区分。
- 检索带来的提升经航班的 bootstrap 不显著；跨机场直接迁移较弱（EGLC F1 约 0.31）；四核试验没有得到可比的加速比，因此不报告 speedup。实时 ADS-B 数据没有标签，只输出候选事件。

## 数据

| 数据 | 来源 | 许可 | 位置 |
|---|---|---|---|
| 五机场进场航迹（2019.10–11） | 4TU.ResearchData，DOI [10.4121/20411868](https://doi.org/10.4121/20411868) | CC BY-NC-SA 3.0 | 附件包 `data/`；GitHub [Release v1.0-data](https://github.com/EtherealLu/AeroHold/releases/tag/v1.0-data) |
| 6 分钟窗口人工标签 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns)，Olive 等，JOAS 2025，DOI [10.59490/joas.2024.7943](https://doi.org/10.59490/joas.2024.7943) | 以原仓库为准 | `data/hp_labels.parquet` |
| 当日实时航迹 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) REST API 轮询 | ODbL 1.0 | `live_api/raw/` 留存批次 |

`data/` 中还有 `sample_egll_200k.parquet`（EGLL 前 20 万行）和 `SHA256SUMS`。完整五个机场文件与标签的校验：

```bash
sha256sum -c data/SHA256SUMS
```

只用仓库自带文件跑通清洗链路：

```bash
spark-submit --master 'local[2]' pipeline/ingest/prepare_adsb.py \
  --trajectory "EGLL=file://$PWD/data/sample_egll_200k.parquet" \
  --labels "file://$PWD/data/hp_labels.parquet" \
  --output "file:///tmp/prepare_demo_$(date +%s)"
```

`prepare_adsb.py --help` 有完整参数。完整附件的数据字段与目录约定：`data/` 下应放 `EGLL.parquet`、`EGLC.parquet`、`EIDW.parquet`、`LFPG.parquet`、`EHAM.parquet`、`hp_labels.parquet`；换位置时设置 `ADSB_DOWNLOAD_DIR`。航迹列为 `flight_id`、`callsign`、`icao24`、`timestamp`、`latitude`、`longitude`、`track`、`altitude`、`groundspeed`、`vertical_rate`、`origin`、`squawk`。窗口标签列为 `airport`、`flight_id`、`full_id`、`start`、`stop`、`hp`；窗口按 6 分钟、步长约 2 分钟重叠，关联时使用“机场 + 呼号 + 时间范围”。

五机场进场航迹共 77,679,155 个点；有标签的四座机场合计 784,177 个窗口（EGLC 35,180、EGLL 357,920、EIDW 112,445、LFPG 278,632）；EHAM 没有标签。对应计数见 `results/distributed/label_count.csv`。

## 环境

答辩阶段使用两台华为云 ECS。master 运行 NameNode、Spark Master 和 Worker，slave01 运行 DataNode 和 Worker；master 也运行 DataNode。两机均为 Ubuntu 24.04、Hadoop 3.4.3、Spark 3.5.9 Standalone、Java 11、Python 3.12。Spark Standalone 的 `conf/spark-env.sh` 中设置 `SPARK_LOCAL_HOSTNAME=master`，否则跨网段时 slave01 拉取数据会报 `FetchFailedException`。Spark ML 的 driver/executor 环境需要 `setuptools`；`screen.html` 依赖仓库附带的 Apache ECharts 5.6.0。

启动脚本读取的环境变量：

| 变量 | 默认 | 作用 |
|---|---|---|
| `ADSB_HOME` | 仓库根目录 | 代码与数据的根目录（`live_api/run_live_api.sh`） |
| `ADSB_SPARK_MASTER` | `spark://master:7077` | Spark 提交地址（`scripts/run_on_ecs.sh`） |
| `ADSB_HDFS_ROOT` | `hdfs:///user/$USER/adsb` | HDFS 输出根 |
| `ADSB_DOWNLOAD_DIR` | `data/` | 数据下载目录 |
| `ADSB_RUN_ID` | 自动生成 | 分阶段运行时手动保持一致 |
| `ADSB_DRIVER_HOST` / `ADSB_DRIVER_BIND` | 当前主机名 / 本机地址 | driver 注册地址，跨公网时必须可达 |
| `LIVE_PY` | `$ADSB_HOME/.venvs/adsb-ml/bin/python` | 实采链路解释器 |
| `ADSB_RF_MODEL` | 原实验 RF-Multi 的 HDFS 路径 | 实采推理读取的模型 |
| `MASTER_IP` | `ADSB_DRIVER_BIND` | Spark driver 绑定地址 |

## 复现流程

1. `pipeline/ingest/prepare_adsb.py` 清洗并按“机场 + 呼号 + 时间范围”关联标签；`partition_flights.py` 按航班哈希分桶。
2. `pipeline/features/geometry_features_batch.py` 计算 3/6/12 分钟多尺度几何特征；`pipeline/models/split_geometry_egll.py` 按航班划分 train/val/test。
3. `pipeline/models/` 下单源训练、质量上下文、难负例、RF 多尺度等模型选择阈值；`prepare_retrieval_egll.py`、`evaluate_retrieval_egll.py` 在验证集上选择检索参数。
4. `predict_final_models.py` → `evaluate_final_models.py`（独立测试集）；`events/reconstruct_events.py`、`mine_egll_events.py` 生成事件；`events/build_event_database.py` 建 SQLite 事件库。
5. 多机场：`prepare_multisource.py`、`train_multisource_rf.py`，再做检索与 LFPG 留出评价。
6. 实采：`bash live_api/run_live_api.sh collect 80`，之后 `bash live_api/run_live_api.sh process`；流式：`live_api/stream_detect.py` + `live_api/stream_feeder.py`，结果写入 `outputs/stream`。页面里当前作业、在线实采留档、离线回放三个来源互不替代。
7. 大屏：`python viz/serve_aerohold.py <事件批次目录> 8766`。事件批次目录里需要有 `egll_events.sqlite`、`egll_event_summary.json` 和对应统计文件。

各脚本参数、上下游 HDFS 路径和原始运行号在脚本默认值中，复现时按实际机器替换。`scripts/distributed/` 下保留双节点计数与训练的提交脚本；它们保留了当时的虚拟环境、主机地址和运行目录，换机器时请设置环境变量。完整依赖与版本见 `requirements.txt`、`requirements-viz.txt`。

## Hadoop MapReduce 标签计数

`mapreduce/` 用 Hadoop Streaming 对窗口标签做“机场 + 是否盘旋”计数，输入 784,177 行，输出 8 行。报告 2.3 节的本算例由 LocalJobRunner 完成，Spark RDD 版本见 `results/distributed/`，两者计数一致。

```bash
python mapreduce/prepare_input.py data/hp_labels.parquet /tmp/labels.tsv
wc -l /tmp/labels.tsv
hdfs dfs -mkdir -p /user/hadoop/adsb/mapreduce
hdfs dfs -put /tmp/labels.tsv /user/hadoop/adsb/mapreduce/labels.tsv
OUT=/user/hadoop/adsb/mapreduce/out-$(date -u +%Y%m%dT%H%M%SZ)
bash mapreduce/run.sh /user/hadoop/adsb/mapreduce/labels.tsv "$OUT"
hdfs dfs -cat "$OUT/part-*"
```

预期 8 行为 `eglc false 35105`、`eglc true 75`、`egll false 311396`、`egll true 46524`、`eidw false 109410`、`eidw true 3035`、`lfpg false 278444`、`lfpg true 188`。

## 流式检测

流式检测使用 Spark Structured Streaming，输入为轮询写入的 JSON 快照，输出 `status.json` 与追加的 `alerts.jsonl`。手动回放时开两个终端、使用同一个输入目录：

```bash
mkdir -p live_api/stream_in
spark-submit --master 'local[2]' live_api/stream_detect.py \
  "file://$PWD/live_api/stream_in" outputs/stream
```

```bash
python3 live_api/stream_feeder.py replay live_api/raw live_api/stream_in --speedup 6
```

实时轮询只需把第二条换成 `python3 live_api/stream_feeder.py live live_api/stream_in --minutes 15 --interval 10`。服务默认读取 `outputs/stream/status.json`（可用 `AEROHOLD_STREAM_DIR` 改目录），页面每 5 秒读取一次；超过 45 秒没有新批就显示“最后一批结果”。在线实采留档与离线回放在 `results/streaming/`，页面上的“当前作业 / 在线实采留档 / 离线回放”分别读取这三处数据。

## 测试与校验

```bash
python -m unittest discover -s tests -v
python verify.py
```

`verify.py` 在完整合并两个 ZIP 后核对程序与附件清单。大规模数据文件（五个机场 parquet）在附件和 Release 中，GitHub 仅保留标签、样本、代码与最终结果。

## 说明与限制

- 等待事件由 6 分钟窗口（步长约 2 分钟）拼接，窗口置信度不等于事件级置信度；事件评价同时报告事件 F1 和时间 IoU。
- 选择性检索的查询量下降是参数研究结果，不代表端到端耗时同比下降；LFPG 留出评价使用源机场冻结模型。
- Spark 批处理使用两个 Worker 的结果已在 `results/distributed/` 中保留；流式处理是 `local[2]` 单机状态，不宣称分布式。Hadoop Streaming 标签计数算例使用 LocalJobRunner，与 Spark RDD 计数互相独立。
- 所有指标均为课程项目数据上的描述性比较，没有宣称统计显著，也不声称得到过稳定的加速比。

## 许可

本组编写的代码采用 MIT 许可（见 `LICENSE`）。数据来自 4TU.ResearchData、OpenSky Network、xoolive/holding_patterns 与 adsb.lol，按各自来源的许可使用。
