#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
set -euo pipefail

if [[ -f /etc/profile.d/bigdata.sh ]]; then source /etc/profile.d/bigdata.sh; fi
cd -- "$ADSB_HOME" || exit 1

RUN=${1:?}
ROOT=hdfs:///user/hadoop/adsb/runs

export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$ADSB_HOME/.venvs/adsb-ml/bin/python}"
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON

submit() {
    spark-submit \
        --master spark://master:7077 \
        --total-executor-cores 1 \
        --executor-cores 1 \
        --executor-memory 768m \
        --driver-memory 512m \
        --py-files "$ADSB_HOME/pipeline/features/geometry_features_batch.py" \
        --conf spark.driver.host=$ADSB_DRIVER_HOST \
        --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} \
        --conf spark.driver.port=47000 \
        --conf spark.driver.blockManager.port=47001 \
        --conf spark.blockManager.port=47111 \
        --conf spark.port.maxRetries=0 \
        --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
        --conf spark.sql.session.timeZone=UTC \
        --conf spark.sql.shuffle.partitions=32 \
        --conf spark.sql.files.maxPartitionBytes=33554432 \
        --conf spark.sql.parquet.columnarReaderBatchSize=256 \
        --conf spark.eventLog.enabled=true \
        --conf "spark.eventLog.dir=file://$PWD/outputs/$RUN/spark-events" \
        "$@"
}

mkdir -p "outputs/$RUN/spark-events"

for AIRPORT in EIDW LFPG; do
    case "$AIRPORT" in
        EIDW)
            PREP=$ROOT/eidw-repacked-20261128T080300Z/prepared
            ;;
        LFPG)
            PREP=$ROOT/lfpg-repacked-20261128T084348Z/prepared
            ;;
    esac

    PART=$ROOT/$RUN/$AIRPORT/partitioned
    FEAT=$ROOT/$RUN/$AIRPORT/features

    if hdfs dfs -test -e "$PART/points/_SUCCESS" &&
       hdfs dfs -test -e "$PART/windows/_SUCCESS"; then
        echo "$AIRPORT partition already exists"
    elif hdfs dfs -test -e "$PART"; then
        echo "Incomplete partition: $PART"
        exit 1
    else
        submit "$ADSB_HOME/pipeline/ingest/partition_flights.py" \
            --prepared "$PREP" \
            --output "$PART" \
            --buckets 64 \
            2>&1 | tee -a "outputs/$RUN/$AIRPORT-partition.log"
    fi

    submit "$ADSB_HOME/pipeline/features/geometry_multiairport.py" \
        "$AIRPORT" "$PREP" "$PART" "$FEAT" \
        2>&1 | tee -a "outputs/$RUN/$AIRPORT-geometry.log"
done
