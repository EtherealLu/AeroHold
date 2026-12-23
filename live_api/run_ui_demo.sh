#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
# 小数据量（1 个批次）的双节点运行，结束后让应用多停留 HOLD 秒，方便截 4040 的 Jobs/Stages/Executors
if [[ -f /etc/profile.d/bigdata.sh ]]; then source /etc/profile.d/bigdata.sh; fi
cd -- "$ADSB_HOME" || exit 1
export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$ADSB_HOME/.venvs/adsb-ml/bin/python}"
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON
export HOLD_UI_SECONDS=${HOLD:-480}
EV=${ADSB_HOME}/outputs/scale-benchmark/spark-events
mkdir -p "$EV"
spark-submit --master spark://master:7077 --driver-memory 768m \
    --total-executor-cores 4 --executor-cores 2 --executor-memory 768m \
    --conf spark.driver.host=$ADSB_DRIVER_HOST --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} \
    --conf spark.driver.port=47000 --conf spark.driver.blockManager.port=47001 \
    --conf spark.blockManager.port=47111 --conf spark.port.maxRetries=0 \
    --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
    --conf spark.sql.shuffle.partitions=8 --conf spark.eventLog.enabled=true \
    --conf spark.eventLog.dir=file://$EV \
    live_api/scale_benchmark.py 2nodes-4cores-1batch-ui 1
