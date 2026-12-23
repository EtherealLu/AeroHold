#!/usr/bin/env bash
# Run each phase separately from the hadoop account on master.
set -eo pipefail
source /etc/profile.d/bigdata.sh
set -u
cd -- "$(dirname -- "$0")/.."
phase=$1
id=$2
[[ $(id -un) == hadoop && $(hostname -s) == master ]]
[[ "$id" =~ ^rc-[0-9]{8}T[0-9]{6}$ ]] || { echo "Expected rc-YYYYMMDDTHHMMSS"; exit 2; }
[[ "$phase" == sample || "$phase" == fit ]] || exit 2
export HADOOP_CONF_DIR=/usr/local/hadoop/etc/hadoop-02b
export PYSPARK_PYTHON=/home/hadoop/.venvs/adsb-ml/bin/python
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON
export ADSB_RUNS_ROOT=hdfs:///user/hadoop/adsb/recheck/$id
export ADSB_RF_MODEL=hdfs:///user/hadoop/adsb/runs/rf-egll-20261129T142319Z/models/RF-Multi
unset ADSB_LEGACY_CHECKS
src=hdfs:///user/hadoop/adsb/runs/multisource-20261205T162632Z/source
dst=$ADSB_RUNS_ROOT/sample/source
run=rf-$id
out=$PWD/checks/$id
[[ -x "$PYSPARK_PYTHON" && -r "$HADOOP_CONF_DIR/hdfs-site.xml" ]]
[[ $(hdfs getconf -confKey dfs.client.use.datanode.hostname) == true ]]
hdfs dfs -test -d "$src"
hdfs dfs -test -d "$ADSB_RF_MODEL/metadata"
if [[ "$phase" == sample ]]; then
    if hdfs dfs -test -e "$ADSB_RUNS_ROOT"; then echo "Choose a new run ID"; exit 1; fi
    mkdir -p checks
    mkdir "$out"
    params=(--conf spark.hadoop.dfs.replication=2 pipeline/models/sample_multisource_small.py "$src" "$dst")
else
    [[ -f "$out/sample.ok" && ! -e "outputs/$run" ]]
    hdfs dfs -test -e "$dst/_SUCCESS"
    if hdfs dfs -test -e "$ADSB_RUNS_ROOT/$run"; then echo "Training output exists"; exit 1; fi
    params=(pipeline/models/train_multisource_rf.py sample "$run")
fi

check_blocks() {
    hdfs fsck "/user/hadoop/adsb/recheck/$id/sample/source" -files -blocks -locations | tee "$out/$phase.fsck"
    awk '/Live_repl=/ {n++; if ($0 !~ /Live_repl=2([^0-9]|$)/ || $0 !~ /192[.]168[.]0[.]226:9866/ || $0 !~ /1[.]95[.]67[.]205:9866/) bad++}
         /Status: HEALTHY/ {healthy=1}
         END {print "Blocks checked", n+0, "unexpected", bad+0; exit !(healthy && n>=2 && !bad)}' "$out/$phase.fsck"
}

events=$out/$phase-events
mkdir "$events"
if [[ "$phase" == fit ]]; then check_blocks; fi
echo "Phase $phase, run $id, events $events"
date -Is
rc=0
spark-submit \
  --master spark://master:7077 --deploy-mode client \
  --total-executor-cores 2 --executor-cores 1 --executor-memory 512m --driver-memory 512m \
  --conf spark.dynamicAllocation.enabled=false --conf spark.speculation=false \
  --conf spark.driver.host=master --conf spark.driver.bindAddress=192.168.0.226 \
  --conf spark.driver.port=47000 --conf spark.blockManager.port=47111 \
  --conf spark.driver.blockManager.port=47112 --conf spark.port.maxRetries=0 \
  --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
  --conf "spark.driver.extraClassPath=$HADOOP_CONF_DIR" \
  --conf "spark.executor.extraClassPath=$HADOOP_CONF_DIR" \
  --conf "spark.executorEnv.HADOOP_CONF_DIR=$HADOOP_CONF_DIR" \
  --conf "spark.executorEnv.PYSPARK_PYTHON=$PYSPARK_PYTHON" \
  --conf spark.sql.shuffle.partitions=8 --conf spark.sql.adaptive.enabled=false \
  --conf spark.sql.files.maxPartitionBytes=8388608 --conf spark.sql.files.openCostInBytes=8388608 \
  --conf spark.sql.parquet.columnarReaderBatchSize=256 \
  --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=file://$events" \
  --conf spark.eventLog.compress=false --conf spark.eventLog.rolling.enabled=false \
  "${params[@]}" 2>&1 | tee "$out/$phase.log" || rc=$?
echo "$rc" | tee "$out/$phase.exit"
date -Is
if (( rc != 0 )); then exit "$rc"; fi
if [[ "$phase" == sample ]]; then
    hdfs dfs -test -e "$dst/_SUCCESS"
    timeout 120s hdfs dfs -setrep -w 2 "$dst"
    check_blocks
    touch "$out/sample.ok"
else
    for model in Multi-RF Balanced-RF; do
        hdfs dfs -test -d "$ADSB_RUNS_ROOT/$run/models/$model/metadata"
        hdfs dfs -test -e "$ADSB_RUNS_ROOT/$run/validation/$model/_SUCCESS"
    done
    test -s "outputs/$run/thresholds.json"
    test -s "outputs/$run/validation_metrics.csv"
    files=("$events"/app-*)
    [[ ${#files[@]} == 1 && ${files[0]} != *.inprogress ]]
    "$PYSPARK_PYTHON" scripts/audit_rf_events.py "${files[0]}" "$run" | tee "$out/fit.audit"
fi
