# 运行与复现说明

本仓库是可复现的代码、运行脚本与实验结果摘要，**不是从空白环境一键重跑的自动流水线**。五个机场的原始航迹与逐窗口标签通过 GitHub Release v1.0-data 随仓库发布（`data/` 另有标签、EGLL 样本与校验清单），下载方式见 `data/README.md`；模型二进制、HDFS 输出、Milvus 向量库和运行日志不入库，按下面步骤生成。

脚本里有部分 HDFS 路径和运行 ID 对应我们当时的运行目录（例如 `runs/geometry-egll-20261129T111238Z/features`），复现时按自己的运行 ID 替换。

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

### 部署时踩过的坑（重要）

Spark Worker 默认用本机 IP 注册。我们两台机器分属不同账号、只能经公网互访，master 的 Worker 用私网 IP 注册后 slave01 拉不到数据，出现 `FetchFailedException` 与 stage 重跑。解决办法是在 master 的 `conf/spark-env.sh` 增加：

```bash
export SPARK_LOCAL_HOSTNAME=master
```

然后重启该节点的 Worker，使两个 Worker 都以主机名注册。同时 `/etc/hosts` 里本机写内网 IP、对端写公网 IP。

另外 HDFS 只有一个 DataNode（在 slave01），master 上的 executor 读数据要跨公网，这也是双节点跑起来比单核慢的原因。小数据量作业建议直接用 `--master 'local[2]'`。

## 二、数据准备

| 数据 | 来源 | 许可 |
|---|---|---|
| 五机场进场航迹（2019.10–11） | 4TU.ResearchData，DOI 10.4121/20411868 | CC BY-NC-SA 3.0 |
| 6 分钟窗口人工标注 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns) | 以原仓库为准 |
| 当日实采航迹 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) REST API | ODbL 1.0 |

- 4TU 的 `.parquet.gz` 文件实际是未压缩的 parquet，直接用 `pandas.read_parquet` 读取，不要 `gunzip`。
- 标注文件的 `flight_id` 与航迹文件编号方式不同，需按“呼号 + 时间范围”关联；脚本见 `scripts/check_adsb_labels.py`。
- adsb.lol 不带 key 时每个 IP 每天 500 次请求，采集间隔设 10 秒约 80 分钟用尽配额。

数据下载后在 HDFS 建原始目录，再运行清洗脚本。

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

```bash
# 采集（后台运行，默认 10 秒一次）
python3 live_api/collect_adsb_live.py live_api/raw --minutes 80 --interval 10

# 转换 + 上传 HDFS + Spark 清洗 + 冻结模型推理 + 事件与出图
MASTER_IP=<master私网IP> bash live_api/run_live_api.sh process
```

流处理：

```bash
# 用已采集的快照按倍速回放，驱动一个目录流
python3 live_api/stream_feeder.py replay live_api/raw live_api/stream_in --speedup 6

# 微批告警（当前在本机 2 核执行，数据量小，未走双节点）
spark-submit --master 'local[2]' live_api/stream_detect.py file://$PWD/live_api/stream_in outputs/stream
```

流中的判定用规则（净转角 ≥ 300°、方向一致性 ≥ 0.8、闭合度 ≥ 0.6、中位高度 ≥ 5000 ft、跨度 ≥ 5 分钟），每批约 0.1 秒；报警航段再交给冻结的随机森林批量复核。规则阈值参照历史数据上规则法基线，并在演示数据上目视核对后收紧，未在标注数据上系统调优。

## 五、可视化

```bash
python3 viz/serve_aerohold.py outputs/full-egll-20261129T153410Z 8766
```

- `viz/public/screen.html`：交互大屏，历史回放与实采两种模式。ECharts 依赖 `echarts.min.js`，仓库未包含，首次使用前按 `viz/public/README-echarts.txt` 下载到同目录。
- `viz/public/dashboard.html`：分析工作台，含等待空域网格、小时并发、特征探索、跨机场评价。
- 画面数据来自 SQLite 事件库（`build_event_database.py` 生成）与 `operations-assets/*.json`。

## 六、结果对照

`results/` 下是实验输出摘要，各文件含义见 README 的“主要结果”一节。仓储中不含模型，复跑得到的数值应与之一致；允许的差异来自 Spark 版本与分区数变化。

## 七、口径说明（避免误读）

1. “耗时降低 34%”是**时序连接的时间桶宽度优化**（120 秒 → 240 秒）在四批两轮上的累计耗时对比，不是并行加速比。
2. 双节点在该数据规模下**没有加速**：同一 44,014 窗口子集，1 核单节点约 53 秒，4 核双节点超过 900 秒，原因是跨公网 Shuffle 与跨节点读 HDFS 的开销超过并行收益。
3. 选择性检索把检索次数从 32,751 降到 4,291（−86.9%），F1 与全量检索持平；相对随机森林的提升（+0.38 个百分点）经航班 bootstrap 检验区间包含 0，未达统计显著。
4. 实采数据无人工标签，只做航迹形态核查，不报告准确率；API 约 10 秒一个点，比训练数据稀疏，完整窗口仅 10/813。
5. 事件级最优模型与窗口级最优模型不同：戴高乐留出机场上，窗口级最好的是多源 + 检索，事件级最好的是普通多源随机森林。

## 八、实采接口与复现

### 页面数据来源

- **历史回放**：outputs/full-egll-20261129T153410Z/egll_events.sqlite，2019-10-01 至 11-30、357,920 个窗口。
- **今日实采**：iz/public/operations-assets/live_candidates.json，由 live_api/run_live_api.sh process 生成，
  服务端通过 /api/live 暴露，页面每 60 秒取一次。

### 接口

\begin{verbatim}
GET /api/live   返回最近一次实采快照，含 updated_at 与 poll_seconds
\end{verbatim}

### 复现步骤

\begin{verbatim}
bash live_api/run_live_api.sh collect 30
bash live_api/run_live_api.sh process
python3 live_api/export_live_screen.py outputs/live-<RUN> live_api/raw
python3 viz/serve_aerohold.py outputs/full-egll-20261129T153410Z 8766
\end{verbatim}

process 提交到 spark://master:7077，需要 master 与 slave01 的 Worker 都在线。

### 仓库内容与不包含的内容

仓库包含：pipeline/（离线分析脚本）、live_api/（采集与在线推理）、iz/（三个页面与资产）、
esults/（指标汇总）。

不包含：原始 ADS-B parquet、事件库 sqlite、模型 pkl、HDFS 中间目录。这些体积大且可由 pipeline/ 重新生成。
