# Hadoop MapReduce 标签计数算例（对应报告 2.3 节）

用 Hadoop Streaming 对公开标注做一次最简单的计数：按 `机场 + 是否盘旋` 分组统计窗口数。
输入是 `hp_labels.parquet` 的逐窗口标签（784,177 行），输出 8 行（4 座有标注机场 × 2 类）。

## 文件

| 文件 | 作用 |
|---|---|
| `prepare_input.py` | 把 `data/hp_labels.parquet` 转成制表符分隔的 TSV，每行 `airport\tlabel` |
| `mapper.py` | 读一行，输出 `(airport, label)\t1` |
| `reducer.py` | 把相同键的计数相加；同时兼作 Combiner，Map 端先聚合 |
| `run.sh` | 提交作业的完整命令 |

## 运行

```bash
# 1) 生成输入
python mapreduce/prepare_input.py data/hp_labels.parquet /tmp/labels.tsv
wc -l /tmp/labels.tsv                      # 784177

# 2) 放到 HDFS
hdfs dfs -mkdir -p /user/hadoop/adsb/mapreduce
hdfs dfs -put -f /tmp/labels.tsv /user/hadoop/adsb/mapreduce/labels.tsv
hdfs dfs -rm -r -f /user/hadoop/adsb/mapreduce/out

# 3) 提交
bash mapreduce/run.sh

# 4) 看结果
hdfs dfs -cat /user/hadoop/adsb/mapreduce/out/part-00000
```

## 预期结果

```
EGLC	false	35105
EGLC	true	75
EGLL	false	311396
EGLL	true	46524
EIDW	false	109410
EIDW	true	3035
LFPG	false	278444
LFPG	true	188
```

报告 2.3 节记录的计数器与本算例一致：Map 输入/输出 784,177 条，Combiner 输出与 Reduce 输出各 8 条。
EHAM 没有标注，因此不出现。

## 说明

- 本算例在原集群上即用 Hadoop Streaming 加 `hadoop-mapreduce-examples` 风格的 `hadoop jar hadoop-streaming` 提交，
  只需 Hadoop 3.4.3，不依赖 Spark。
- `run.sh` 里 `HADOOP_STREAMING` 用环境变量覆盖，默认指向
  `$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.4.3.jar`。
- 只读标签文件，不触发任何训练或推理，跑完约一分钟。
