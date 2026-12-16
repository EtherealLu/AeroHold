# 运行与复现说明

本仓库是可复现的代码、运行脚本与实验结果摘要，**不是从空白环境一键重跑的自动流水线**。五个机场的原始航迹与逐窗口标签通过 GitHub Release v1.0-data 随仓库发布（`data/` 另有标签、EGLL 样本与校验清单），下载方式见 `data/README.md`；模型二进制、HDFS 输出、Milvus 向量库和运行日志不入库，按下面步骤生成。

脚本里有部分 HDFS 路径和运行 ID 对应我们当时的运行目录（例如 `runs/geometry-egll-20261129T111238Z/features`），复现时按自己的运行 ID 替换。

## 查看大屏

在仓库根目录运行 `python3 viz/serve_aerohold.py`，浏览器打开 http://127.0.0.1:8766/ 。随仓库发布的统计图、峰值航迹和实采快照可以直接查看。使用远程服务器时，先在 VS Code 的“端口”面板转发 8766。

历史事件的逐条检索依赖 SQLite。若已保存事件库和同批次的 `egll_event_summary.json`，按第五节启动。下文介绍从原始数据开始计算的步骤。

## 一、环境

| 项目 | 版本 | 说明 |
|---|---|---|
| 操作系统 | Ubuntu 24.04 | 两台华为云 ECS |
| Java | 11 | Hadoop 与 Spark 共用同一 JDK |
| Hadoop | 3.4.3 | master 上 NameNode，slave01 上 DataNode |
| Spark | 3.5.9 | Standalone 模式（`spark://master:7077`），两台各 2 核 1 GB |
| Python | 3.12.3 | PySpark 版本需与 Spark 一致 |

**两个 Python 环境的分工**（实际运行时的配置）：

| 环境 | 用途 | 依赖 |
|---|---|---|
| `.venvs/adsb-ml` | Spark MLlib 训练与推理（driver 与 executor 都用它） | pyspark、numpy、setuptools（`pyspark.ml` 需要 `distutils`，故不能缺 setuptools） |
| `.venv-viz` | 数据转换、事件合并、出图 | numpy、pandas、pyarrow、matplotlib、pymilvus |

提交作业时用 `export PYSPARK_PYTHON` 和 `PYSPARK_DRIVER_PYTHON` 指向目标环境；提交流处理作业时 driver 端要用 `.venv-viz`（需要 pandas 和 matplotlib）。

### 双节点配置

Spark Worker 默认用本机 IP 注册。我们两台机器分属不同账号、只能经公网互访，master 的 Worker 用私网 IP 注册后 slave01 拉不到数据，出现 `FetchFailedException` 与 stage 重跑。解决办法是在 master 的 `conf/spark-env.sh` 增加：

```bash
export SPARK_LOCAL_HOSTNAME=master
```

然后重启该节点的 Worker，使两个 Worker 都以主机名注册。同时 `/etc/hosts` 里本机写内网 IP、对端写公网 IP。

HDFS 只有一个 DataNode，位于 slave01。master 上的 Executor 读取数据要经过公网。实验中的小规模流回放在 `local[2]` 模式运行。

## 二、数据准备

| 数据 | 来源 | 许可 |
|---|---|---|
| 五机场进场航迹（2019.10–11） | 4TU.ResearchData，DOI 10.4121/20411868 | CC BY-NC-SA 3.0 |
| 6 分钟窗口人工标注 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns) | 以原仓库为准 |
| 当日实采航迹 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) REST API | ODbL 1.0 |

- 4TU 的 `.parquet.gz` 文件实际是未压缩的 parquet，直接用 `pandas.read_parquet` 读取，不要 `gunzip`。
- 标注文件的 `flight_id` 与航迹文件编号方式不同，需按“呼号 + 时间范围”关联；脚本见 `scripts/check_adsb_labels.py`。
- 实采前核对接口的可用配额。按当前脚本每 5 秒请求一次，30 分钟约发出 360 次请求。

### 清洗、标签关联和规则基线

在两个节点安装匹配的 Python 环境。以下命令假设 HDFS、Spark Master 和 Worker 已经启动，`hdfs`、`spark-submit` 在 PATH 中。集群运行时请保证两端解释器路径一致。

```bash
export ADSB_HOME="$PWD"
export PYSPARK_PYTHON="$ADSB_HOME/.venvs/adsb-ml/bin/python"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
export ADSB_RUN_ID="adsb-$(date -u +%Y%m%dT%H%M%SZ)"
export ADSB_DOWNLOAD_DIR="$ADSB_HOME/data"

bash scripts/run_on_ecs.sh check
# 如已从 Release 下载六个文件并放入 data/，跳过下一行。
bash scripts/run_on_ecs.sh download full
(cd data && sha256sum -c SHA256SUMS)
bash scripts/run_on_ecs.sh ingest full
bash scripts/run_on_ecs.sh prepare full
bash scripts/run_on_ecs.sh baseline full
bash scripts/run_on_ecs.sh evidence full
```

每一步成功后再执行下一步。只验证伦敦城市机场时，将 `full` 换成 `eglc`，跳过六文件校验。分阶段命令须使用同一运行编号。脚本把本地日志写入 `outputs/$ADSB_RUN_ID/`，HDFS 结果默认存放在 `/user/$USER/adsb/runs/$ADSB_RUN_ID/`。检查 `prepare-executors.json` 和 `rule-executors.json` 中各主机的成功任务数。Hadoop 标签计数是单独的算例，见 [MapReduce 说明](mapreduce/README.md)。

## 三、批处理流程

```text
prepare_adsb.py          清洗 + 按呼号/时间对齐标签
partition_flights.py     按航班哈希分桶（EGLL 64 桶、EGLC 16 桶）
geometry_features_batch.py   多尺度特征（3/6/12 分钟 × 转角/闭合度/一致性）
split_geometry_egll.py   按航班隔离的训练/验证/测试划分
train_baselines_egll.py      规则法 + LR 单尺度 + LR 多尺度
train_quality_egll.py        质量门控与缺失处理对照
train_hard_negative_egll.py  难负例加权
train_rf_egll.py             随机森林
prepare_retrieval_egll.py    构建检索案例库（仅训练航班）
evaluate_retrieval_egll.py   验证集网格搜索：触发半径、K、融合权重
predict_final_models.py      冻结模型在测试集与 EGLC 上推理
evaluate_final_models.py     独立测试与跨机场评价
reconstruct_events.py        窗口合并为事件，事件 F1 与时间 IoU
mine_egll_events.py          全量事件、小时分布、并发统计
build_event_database.py      写入 SQLite 供大屏查询
```

多源部分：`prepare_multisource.py` → `train_multisource_rf.py` → `build_multisource_vectors.py` → `build_multisource_index.py` → `evaluate_multisource_retrieval.py`，测试时保存参数后再 `score_multisource.py` → `prepare_coldstart_vectors.py` → `infer_multisource_coldstart.py`，预测结果先做 SHA256 冻结再读目标标签，最后 `evaluate_multisource_coldstart.py` 评价。

所有阈值、检索参数、融合权重都只在验证集上选定；测试集按航班隔离，测试航班不出现在案例库中。

## 四、实采数据与流处理

在仓库根目录执行。默认解释器为 `.venvs/adsb-ml/bin/python`，可用 `LIVE_PY` 指定。以下两步之间要等待采集结束，避免把后到的快照计入另一批的统计。

```bash
bash live_api/run_live_api.sh collect 30
tail -f live_api/collect.log
```

看到 `COLLECTION_DONE` 后按 Ctrl+C 退出日志查看。确认 HDFS 已保存训练好的模型，再执行以下命令。若自行训练，改为本次模型的实际路径。

```bash
export ADSB_RF_MODEL=hdfs:///user/hadoop/adsb/runs/rf-egll-20261129T142319Z/models/RF-Multi
bash live_api/run_live_api.sh process
```

`process` 读取 `live_api/raw/` 中的快照，执行转换、上传、清洗、推理和事件合并。最后由 `export_live_screen.py` 更新 `viz/public/operations-assets/live_candidates.json`。大屏每 60 秒读取一次 `/api/live`，观测时间以快照内容为准。

回放已采集的数据时，在两个终端中分别启动检测和回放，使用同一个输入目录。

```bash
mkdir -p live_api/stream_in
spark-submit --master 'local[2]' live_api/stream_detect.py "file://$PWD/live_api/stream_in" outputs/stream
```

```bash
python3 live_api/stream_feeder.py replay live_api/raw live_api/stream_in --speedup 6
```

流中的判定用规则（净转角 ≥ 300°、方向一致性 ≥ 0.8、闭合度 ≥ 0.6、中位高度 ≥ 5000 ft、跨度 ≥ 5 分钟），每批约 0.1 秒；报警航段再交给冻结的随机森林批量复核。规则阈值参照历史数据上规则法基线，并在演示数据上目视核对后收紧，未在标注数据上系统调优。

## 五、历史事件查询

`mine_egll_events.py` 在全量预测目录生成 `egll_events.csv` 和 `egll_event_summary.json`。随后用 `extract_event_points_egll.py` 关联观测点，`mine_spatial_egll.py` 计算网格驻留时间，`mine_hotspot_regions.py` 生成区域归属。把 HDFS 中的 `event_points`、`event_spatial_quality`、`region_events` 三个 Parquet 目录下载到同一运行目录的 `service-input/`。

在首次建库时执行 `python3 pipeline/build_event_database.py outputs/full-egll-20261129T153410Z`。该脚本按原实验的 14,786 个事件和 1,927,670 个采样点校验。已有数据库时跳过建库，直接启动服务：

```bash
python3 viz/serve_aerohold.py outputs/full-egll-20261129T153410Z 8766
```

- `viz/public/screen.html`：交互大屏，历史回放与实采两种模式。绘图库随仓库提供。
- `viz/public/dashboard.html`：分析工作台，含等待空域网格、小时并发、特征探索、跨机场评价。
- 画面数据来自 SQLite 事件库（`build_event_database.py` 生成）与 `operations-assets/*.json`。

## 六、结果对照

`results/` 下是实验输出摘要，各文件含义见 README 的“主要结果”一节。仓储中不含模型，复跑得到的数值应与之一致；允许的差异来自 Spark 版本与分区数变化。

## 七、口径说明（避免误读）

1. “耗时降低 34%”是**时序连接的时间桶宽度优化**（120 秒 → 240 秒）在四批两轮上的累计耗时对比，不是并行加速比。
2. 单核基准在 44,014 个窗口上用时约 53 秒。双节点四核试验中，两台机器均完成了部分任务，但有一个作业失败。930.74 秒是该次应用的总运行时间，不能用来计算加速比。
3. 选择性检索把检索次数从 32,751 降到 4,291（−86.9%），F1 与全量检索持平；相对随机森林的提升（+0.38 个百分点）经航班 bootstrap 检验区间包含 0，未达统计显著。
4. 实采数据无人工标签，只做航迹形态核查，不报告准确率；API 约 10 秒一个点，比训练数据稀疏，完整窗口仅 10/813。
5. 事件级最优模型与窗口级最优模型不同：戴高乐留出机场上，窗口级最好的是多源 + 检索，事件级最好的是普通多源随机森林。
