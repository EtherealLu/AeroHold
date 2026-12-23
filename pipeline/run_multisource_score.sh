#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
set -eo pipefail

if [[ -f /etc/profile.d/bigdata.sh ]]; then source /etc/profile.d/bigdata.sh; fi
cd -- "$ADSB_HOME" || exit 1

DATASET=${1:?}
RUN=${2:?}

export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$ADSB_HOME/.venvs/adsb-ml/bin/python}"
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON

mkdir -p "outputs/$RUN/spark-events"

spark-submit \
    --master spark://master:7077 \
    --total-executor-cores 1 \
    --executor-cores 1 \
    --executor-memory 768m \
    --driver-memory 512m \
    --conf spark.driver.host=$ADSB_DRIVER_HOST \
    --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} \
    --conf spark.driver.port=47000 \
    --conf spark.driver.blockManager.port=47001 \
    --conf spark.blockManager.port=47111 \
    --conf spark.port.maxRetries=0 \
    --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
    --conf spark.sql.shuffle.partitions=32 \
    --conf spark.sql.files.maxPartitionBytes=33554432 \
    --conf spark.sql.parquet.columnarReaderBatchSize=256 \
    --conf spark.eventLog.enabled=true \
    --conf "spark.eventLog.dir=file://$PWD/outputs/$RUN/spark-events" \
    "$ADSB_HOME/pipeline/models/score_multisource.py" "$DATASET" "$RUN" \
    2>&1 | tee "outputs/$RUN/coldstart_score.log"
