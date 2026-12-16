# 离线分析流水线

本目录是从集群 `~/adsb/` 取回的离线分析脚本，按报告章节归类。历史航迹和标签位置见 [数据说明](../data/README.md)。训练模型保存在 HDFS。

## 阶段与脚本

| 阶段 | 脚本 | 作用 | 报告位置 |
|---|---|---|---|
| 标签关联 | `prepare_adsb.py`、`analyze_labels.py` | 检查标注分布，按机场、呼号和时间范围匹配航班 | 5.2 |
| 清洗与预处理 | `prepare_adsb.py`、`prepare_full_vectors.py` | 字段校验、阶段过滤、去重，输出标准 schema | 5.3 |
| 几何特征 | `geometry_features.py`、`geometry_features_batch.py` | 3/6/12 分钟多尺度几何量（净转角、闭合度、方向一致性） | 6.2 |
| 基线模型 | `train_baselines_egll.py`、`train_rf_egll.py` | 规则基线、逻辑回归、随机森林 | 6.3 / 7.2 |
| 多机场与冷启动 | `train_multisource_rf.py`、`infer_multisource_coldstart.py`、`bootstrap_coldstart.py` | 四机场联合训练与留出评估 | 7.5 |
| 案例检索 | `build_index.py`、`retrieve_unlabelled.py`、`analyze_retrieval_cases.py` | 选择性检索索引、融合打分、案例抽取 | 6.3 / 7.3 |
| 事件重建 | `build_event_database.py`、`reconstruct_events.py` | 窗口合并为连续事件，计算事件级指标 | 6.4 / 7.4 |
| 评估与审计 | `evaluate_final_models.py`、`export_final_evaluation.py`、`audit_*.py` | 指标汇总、跨机场矩阵、结果核对 | 7.2–7.7 |
| 实采推理 | `infer_unlabelled.py` | 加载冻结模型对未标注数据打分 | 6.5 |

## 实采链路

采集与在线部分在 `live_api/`，入口是 `run_live_api.sh`：

```bash
bash live_api/run_live_api.sh collect 30   # 每 5 秒轮询 adsb.lol，采集 30 分钟
bash live_api/run_live_api.sh process      # 转换 -> HDFS -> Spark 清洗 -> 冻结 RF 推理 -> 事件合并
```

`process` 提交到 `spark://master:7077`，两个 Worker 各一个 Executor，中间结果落 HDFS。

## 运行前提

- Python 环境：`/home/hadoop/.venvs/adsb-ml`（pyspark、pandas、pyarrow、matplotlib）
- 模型：通过 `ADSB_RF_MODEL` 指定 HDFS 中的 `models/RF-Multi` 目录，阈值为 0.46
- 特征模块：实采脚本通过 `--py-files` 分发本目录中的 `geometry_features_batch.py`
