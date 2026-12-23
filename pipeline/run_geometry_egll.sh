#!/usr/bin/env bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
set -euo pipefail

cd -- "$ADSB_HOME" || exit 1

RUN="$1"
SRC=hdfs:///user/hadoop/adsb/runs/partition-egll-20261129T105236Z/partitioned
DST=hdfs:///user/hadoop/adsb/runs/$RUN

mkdir -p "outputs/$RUN"
exec 9>"outputs/$RUN/run.lock"
flock -n 9

for B in {0..63}; do
    OUT="$DST/batch-$B/features"
    LOG="$PWD/outputs/$RUN/batch-$B"

    mkdir -p "$LOG/spark-events"

    if hdfs dfs -test -e "$OUT/_SUCCESS" &&
       grep -q GEOMETRY_FEATURES_SUCCESS "$LOG/geometry.log"; then
        printf 'BATCH=%s SKIPPED\n' "$B"
        continue
    fi

    if hdfs dfs -test -e "$OUT"; then
        printf 'BATCH=%s INCOMPLETE_OUTPUT\n' "$B"
        exit 1
    fi

    printf 'BATCH=%s START %s\n' "$B" "$(date '+%F %T')"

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
        --conf spark.sql.parquet.columnarReaderBatchSize=256 \
        --conf spark.sql.files.maxPartitionBytes=33554432 \
        --conf spark.eventLog.enabled=true \
        --conf "spark.eventLog.dir=file://$LOG/spark-events" \
        "$ADSB_HOME/pipeline/features/geometry_features_batch.py" \
        --prepared "$SRC" \
        --output "$OUT" \
        --airport EGLL \
        --batch "$B" \
        > "$LOG/geometry.log" 2>&1

    hdfs dfs -test -e "$OUT/_SUCCESS"
    grep -q GEOMETRY_FEATURES_SUCCESS "$LOG/geometry.log"

    grep '|EGLL' "$LOG/geometry.log"
    printf 'BATCH=%s SUCCESS %s\n' "$B" "$(date '+%F %T')"
done

printf 'ALL_BATCHES_SUCCESS\n'
