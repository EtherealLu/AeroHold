#!/usr/bin/env bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
set -euo pipefail

cd -- "$ADSB_HOME" || exit 1

export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$ADSB_HOME/.venvs/adsb-ml/bin/python}"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"

RUN=distributed-$(date -u +%Y%m%dT%H%M%SZ)
D="$PWD/outputs/$RUN"

H=/user/hadoop/adsb/runs
SRC="$H/partition-egll-20261129T105236Z/partitioned"

mkdir -p "$D"

hdfs dfs -test -e "$SRC/points/batch=0"
hdfs dfs -test -e "$SRC/windows/batch=0"

curl -fsS http://127.0.0.1:8080/json/ > "$D/workers.json"

python3 - "$D/workers.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
w=[x for x in d["workers"] if x["state"]=="ALIVE"]
assert len(w)>=2, "Two live workers required"
for x in w:
    print(x["host"],x["cores"],x["memory"])
assert sum(
    x["cores"]-x["coresused"]>=1
    and x["memory"]-x["memoryused"]>=768
    for x in w
)>=2, "Insufficient resources on two workers"
PY

printf 'configuration,cores,batch,elapsed_seconds\n' \
    > "$D/benchmark.csv"

for C in 2 1
do
    NAME="cores-$C"

    mkdir -p "$D/$NAME/events"

    START=$(date +%s.%N)

    spark-submit \
        --master spark://master:7077 \
        --total-executor-cores "$C" \
        --executor-cores 1 \
        --executor-memory 768m \
        --driver-memory 512m \
        --conf spark.executor.instances="$C" \
        --conf spark.dynamicAllocation.enabled=false \
        --conf spark.driver.host=$ADSB_DRIVER_HOST \
        --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} \
        --conf spark.driver.port=47000 \
        --conf spark.driver.blockManager.port=47001 \
        --conf spark.blockManager.port=47111 \
        --conf spark.port.maxRetries=0 \
        --conf spark.scheduler.minRegisteredResourcesRatio=1.0 \
        --conf spark.scheduler.maxRegisteredResourcesWaitingTime=60s \
        --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
        --conf spark.sql.shuffle.partitions=32 \
        --conf spark.sql.files.maxPartitionBytes=33554432 \
        --conf spark.sql.parquet.columnarReaderBatchSize=256 \
        --conf spark.eventLog.enabled=true \
        --conf spark.eventLog.compress=false \
        --conf "spark.eventLog.dir=file://$D/$NAME/events" \
        "$ADSB_HOME/pipeline/features/geometry_features_batch.py" \
        --prepared "$SRC" \
        --output "$H/$RUN/$NAME/features" \
        --airport EGLL \
        --batch 0 \
        > "$D/$NAME/spark.log" 2>&1

    END=$(date +%s.%N)

    grep GEOMETRY_FEATURES_SUCCESS "$D/$NAME/spark.log"

    python3 - "$NAME" "$C" "$START" "$END" <<'PY' \
        | tee -a "$D/benchmark.csv"
import sys
name,c,start,end=sys.argv[1:]
print(f"{name},{c},0,{float(end)-float(start):.6f}")
PY

    hdfs dfs -Ddfs.client.use.datanode.hostname=true \
        -get "$H/$RUN/$NAME/features" "$D/$NAME/"
done

echo "$RUN"
