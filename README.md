# AeroHold：基于 Hadoop 与 Spark 的机场空中等待识别与时空分析

《大数据架构与技术》课程项目（重庆大学，2026 秋）。作者：AeroHold 小组（2 人）。

从 ADS-B 进近航迹中识别飞机的空中等待盘旋，把窗口预测合并成连续等待事件，再统计机场的等待时长、热点区域和并发。

## 查看结果

在仓库根目录执行：

```bash
python3 viz/serve_aerohold.py
```

打开 [监测大屏](http://127.0.0.1:8766/screen.html) 或 [分析工作台](http://127.0.0.1:8766/dashboard.html)。Windows 上可用 `python`。大屏使用仓库中的统计结果、峰值时刻 23 架飞机的航迹和 12 月 6 日的实采快照，启动时只需要 Python 3。工作台地图需要联网。

按日期、区域和航班查询全部 14,786 个历史事件时，把事件库所在目录作为参数传入。生成步骤见 [运行说明](RUNBOOK.md)。

## 数据

| 数据 | 来源 | 许可 | 位置 |
|---|---|---|---|
| 五机场进场航迹（2019.10–11） | 4TU.ResearchData, DOI [10.4121/20411868](https://doi.org/10.4121/20411868) | CC BY-NC-SA 3.0 | [Release v1.0-data](https://github.com/EtherealLu/AeroHold/releases/tag/v1.0-data) 附件 |
| 6 分钟窗口人工标签 | [xoolive/holding_patterns](https://github.com/xoolive/holding_patterns)，Olive et al., JOAS 2025, DOI 10.59490/joas.2024.7943 | 以原仓库为准 | `data/hp_labels.parquet` |
| 当日实时航迹 | [adsb.lol](https://www.adsb.lol/docs/open-data/api/) REST API 轮询 | ODbL 1.0 | `live_api/` 采集脚本，不存档快照 |

仓库内 `data/` 放标签、EGLL 前 20 万行样本与校验清单 `SHA256SUMS`；五个机场的完整航迹以 Release 附件发布。
也可以用 `bash scripts/run_on_ecs.sh download full` 从 4TU 原始地址拉取。详见 `data/README.md`。
检测任务与标签来自上述论文；本项目的工作是多尺度特征、选择性检索复核、事件挖掘、分布式实现与可视化。

另附 Hadoop MapReduce 标签计数算例（报告 2.3 节）：`mapreduce/` 下有输入生成脚本、mapper、reducer 与运行命令。

## 环境与运行

两台华为云 ECS：master（NameNode、Spark Master、Worker），slave01（DataNode、Worker）。Ubuntu 24.04，Hadoop 3.4.3，Spark 3.5.9 Standalone，Java 11，Python 3.12。Python 依赖：pyspark 3.5.9、numpy、pandas、pyarrow、pymilvus（Milvus Lite）、matplotlib、scikit-learn、umap-learn。

环境配置、分阶段运行命令和结果说明见 [RUNBOOK.md](RUNBOOK.md)。

- 两台云服务器跨网段部署时，我们让 Worker 以主机名注册（master 的 `conf/spark-env.sh` 加 `export SPARK_LOCAL_HOSTNAME=master`），否则 slave01 拉不到数据，报 `FetchFailedException`。
- Spark ML 的 driver/executor 环境需含 `setuptools`（`pyspark.ml` 依赖 `distutils`），可视化与数据转换另有独立环境。
- `viz/public/screen.html` 依赖 `echarts.min.js`，仓库已附 Apache ECharts 5.6.0 及其许可文件。

## 目录

| 目录 | 内容 |
|---|---|
| `RUNBOOK.md` | 环境配置、数据准备、完整运行顺序、部署问题与结果口径 |
| `pipeline/` | Spark 清洗与标签关联（`prepare_adsb.py`）、多尺度特征（`geometry_features_batch.py`）、划分、LR/RF 训练、检索评价、事件重建与挖掘、审计脚本 |
| `scripts/` | spark-submit 启动脚本与标注关联验证（IP 已移除，运行前设置环境变量） |
| `live_api/` | API 采集 → Parquet → HDFS → Spark 清洗 → 冻结模型推理；Structured Streaming 告警；扩展性实验与标签核对 |
| `viz/` | `serve_aerohold.py`（SQLite 事件库 HTTP API）、`public/index.html`（页面索引）、`public/screen.html`（交互大屏）、`public/dashboard.html`（分析工作台） |
| `results/` | 实验汇总 CSV / JSON（指标、阈值、检索网格、分桶耗时） |
| `data/` | 逐窗口标签、EGLL 20 万行样本、`SHA256SUMS` 与数据说明；完整航迹在 Release 附件 |
| `mapreduce/` | Hadoop Streaming 标签计数算例（报告 2.3 节）：输入生成、mapper、reducer、提交命令 |
| `requirements.txt` / `requirements-viz.txt` | 两个环境的 pip 依赖 |

## 运行顺序（摘要）

1. `pipeline/prepare_adsb.py` 清洗并按“呼号 + 时间范围”关联标签 → `partition_flights.py` 航班哈希分桶
2. `geometry_features_batch.py` 计算 3/6/12 分钟多尺度特征 → `split_geometry_egll.py` 按航班划分
3. `train_baselines_egll.py`、`train_quality_egll.py`、`train_rf_egll.py`：阈值在验证集选定
4. `prepare_retrieval_egll.py` → `evaluate_retrieval_egll.py`（验证集选检索参数）→ `predict_final_models.py` → `evaluate_final_models.py`
5. `reconstruct_events.py`、`mine_egll_events.py`、`build_event_database.py`
6. 实采与流处理：`bash live_api/run_live_api.sh collect 80`，之后 `... process`；流式告警见 RUNBOOK 第四节
7. 大屏：`python3 viz/serve_aerohold.py <事件库目录> 8766`，打开 `http://127.0.0.1:8766/`

脚本中的 HDFS 路径与运行 ID 对应我们实际的运行目录，复现时请替换。

## 主要结果（EGLL 独立测试集，按航班隔离）

| 方法 | F1 | AP |
|---|---|---|
| 规则法 | 0.762 | — |
| LR 单尺度 | 0.819 | 0.878 |
| LR 多尺度 | 0.830 | 0.903 |
| RF 多尺度 | 0.853 | 0.930 |
| RF + 选择性检索（4,291 次检索） | 0.857 | 0.931 |

局限：选择性检索相对 RF 的提升经航班 bootstrap 不显著；跨机场直接迁移弱（EGLC F1 ≈ 0.31）；两节点跨公网，四核试验有作业失败，未得到可比的加速比；自适应分桶未超过调优后的固定 240 s 桶；实时数据无标签，只作候选。

## 许可

本组编写的代码采用 MIT 许可（见 `LICENSE`）。数据来自 4TU.ResearchData、OpenSky Network、xoolive/holding_patterns 与 adsb.lol，按各自来源的许可使用，详见 `data/README.md`。

## 换一台机器复现要改的配置

下表列出启动脚本读取的环境变量。训练脚本中的历史运行编号见运行说明。

| 变量 | 默认 | 作用 |
|---|---|---|
| `ADSB_HOME` | 仓库根目录 | 代码与数据的根目录（`live_api/run_live_api.sh`） |
| `ADSB_SPARK_MASTER` | `spark://master:7077` | Spark 提交地址（`scripts/run_on_ecs.sh`） |
| `ADSB_HDFS_ROOT` | `hdfs:///user/$USER/adsb` | HDFS 输出根 |
| `ADSB_DOWNLOAD_DIR` | 仓库下的 `data/` | 数据下载目录 |
| `ADSB_RUN_ID` | 连续运行时自动生成 | 分阶段运行时须手动设置并保持一致 |
| `ADSB_DRIVER_HOST` / `ADSB_DRIVER_BIND` | `$(hostname)` / 本机首个地址 | driver 注册地址（跨公网时必须可达） |
| `LIVE_PY` | `$ADSB_HOME/.venvs/adsb-ml/bin/python` | 实采链路使用的解释器 |
| `ADSB_RF_MODEL` | 原实验 RF-Multi 的 HDFS 路径 | 实采推理时读取的模型 |
| `MASTER_IP` | `ADSB_DRIVER_BIND` | Spark driver 绑定地址（`live_api/run_live_api.sh`） |

`scripts/run_on_ecs.sh` 的 `prepare`/`baseline` 阶段会调用 `../pipeline/` 下的脚本，目录按仓库结构自动定位。
其余入口（`pipeline/` 里的训练与评估脚本）仍以我们当时的运行目录为参数默认值，请按路径提示替换。
