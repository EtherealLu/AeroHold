#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
# 同一份 EGLL 子集、同一份代码，只改变 executor 布局：4 核双节点 vs 1 核，交替各跑两轮
set -eo pipefail
if [[ -f /etc/profile.d/bigdata.sh ]]; then source /etc/profile.d/bigdata.sh; fi
cd -- "$ADSB_HOME" || exit 1
export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$ADSB_HOME/.venvs/adsb-ml/bin/python}"
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON
BATCHES=${1:-8}
EV=${ADSB_HOME}/outputs/scale-benchmark/spark-events
mkdir -p "$EV"
COMMON=(--master spark://master:7077 --driver-memory 768m
    --conf spark.driver.host=$ADSB_DRIVER_HOST --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND}
    --conf spark.driver.port=47000 --conf spark.driver.blockManager.port=47001
    --conf spark.blockManager.port=47111 --conf spark.port.maxRetries=0
    --conf spark.hadoop.dfs.client.use.datanode.hostname=true
    --conf spark.sql.shuffle.partitions=32 --conf spark.eventLog.enabled=true
    --conf spark.eventLog.dir=file://$EV)
TWO_NODES=(--total-executor-cores 4 --executor-cores 2 --executor-memory 768m)
ONE_CORE=(--total-executor-cores 1 --executor-cores 1 --executor-memory 768m)
for round in 1 2; do
    spark-submit "${COMMON[@]}" "${TWO_NODES[@]}" live_api/scale_benchmark.py "2nodes-4cores-r$round" "$BATCHES" 2>&1 | grep -E "label=|SUCCESS|Error|error" || true
    spark-submit "${COMMON[@]}" "${ONE_CORE[@]}" live_api/scale_benchmark.py "1node-1core-r$round" "$BATCHES" 2>&1 | grep -E "label=|SUCCESS|Error|error" || true
done
column -s, -t outputs/scale-benchmark/scaling.csv
