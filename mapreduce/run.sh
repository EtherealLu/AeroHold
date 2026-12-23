#!/usr/bin/env bash
# 提交 Hadoop Streaming 标签计数作业。用法： bash mapreduce/run.sh
set -euo pipefail

HADOOP_HOME=${HADOOP_HOME:-/usr/local/hadoop}
STREAMING_JAR=${HADOOP_STREAMING:-$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.4.3.jar}
ROOT=${ADSB_HDFS_ROOT:-hdfs:///user/$(id -un)/adsb}
INPUT=${1:-$ROOT/mapreduce/labels.tsv}
OUTPUT=${2:-$ROOT/mapreduce/out}
HERE=$(cd "$(dirname "$0")" && pwd)

if hdfs dfs -test -e "$OUTPUT"; then
  echo "输出路径已存在: $OUTPUT" >&2
  echo "请指定新的输出目录" >&2
  exit 1
fi

hadoop jar "$STREAMING_JAR" \
  -D mapreduce.job.name="adsb-label-count" \
  -D mapreduce.job.reduces=1 \
  -D stream.num.map.output.key.fields=2 \
  -D stream.num.reduce.output.key.fields=2 \
  -files "$HERE/mapper.py,$HERE/reducer.py" \
  -mapper "python3 mapper.py" \
  -combiner "python3 reducer.py" \
  -reducer "python3 reducer.py" \
  -input "$INPUT" \
  -output "$OUTPUT"

hdfs dfs -cat "$OUTPUT/part-00000"
