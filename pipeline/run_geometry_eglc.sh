#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
set -euo pipefail

cd -- "$ADSB_HOME" || exit 1

RUN="$1"
SRC=hdfs:///user/hadoop/adsb/runs/partition-eglc-20261128T124137Z/partitioned
DST=hdfs:///user/hadoop/adsb/runs/$RUN

for B in {0..15}; do
    [ "$B" -eq 7 ] && continue

    OUT="$DST/batch-$B/features"
    LOG="$PWD/outputs/$RUN/batch-$B"

    mkdir -p "$LOG/spark-events"

    if hdfs dfs -test -e "$OUT/_SUCCESS" &&
       grep -q GEOMETRY_FEATURES_SUCCESS "$LOG/geometry.log"; then
        continue
    fi

    if hdfs dfs -test -e "$OUT"; then
        echo "INCOMPLETE_BATCH=$B"
        exit 1
    fi

    echo "BATCH=$B START $(date '+%F %T')"

    spark-submit \
        --master spark://master:7077 \
        --deploy-mode client \
        --total-executor-cores 2 \
        --executor-cores 1 \
        --executor-memory 512m \
        --driver-memory 512m \
        --conf spark.driver.host=$ADSB_DRIVER_HOST \
        --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} \
        --conf spark.driver.port=47000 \
        --conf spark.driver.blockManager.port=47001 \
        --conf spark.blockManager.port=47111 \
        --conf spark.port.maxRetries=0 \
        --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
        --conf spark.sql.shuffle.partitions=32 \
        --conf spark.sql.parquet.columnarReaderBatchSize=256 \
        --conf spark.sql.files.maxPartitionBytes=33554432 \
        --conf spark.eventLog.enabled=true \
        --conf "spark.eventLog.dir=file://$LOG/spark-events" \
        "$ADSB_HOME/pipeline/features/geometry_features_batch.py" \
        --prepared "$SRC" \
        --output "$OUT" \
        --airport EGLC \
        --batch "$B" \
        > "$LOG/geometry.log" 2>&1

    hdfs dfs -test -e "$OUT/_SUCCESS"
    grep -q GEOMETRY_FEATURES_SUCCESS "$LOG/geometry.log"

    grep '|EGLC' "$LOG/geometry.log"
    echo "BATCH=$B SUCCESS $(date '+%F %T')"
done

echo "ALL_REMAINING_BATCHES_SUCCESS"
