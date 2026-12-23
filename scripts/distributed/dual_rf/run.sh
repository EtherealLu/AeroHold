#!/usr/bin/env bash
set -eo pipefail
source /etc/profile.d/bigdata.sh
set -u
cd -- "$(dirname "$0")"
[[ $(id -un) == hadoop && $(hostname -s) == master ]]
sha256sum -c SHA256SUMS
export HADOOP_CONF_DIR=/usr/local/hadoop/etc/hadoop-02b
export PYSPARK_PYTHON=/home/hadoop/.venvs/adsb-ml/bin/python
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON
export ADSB_RF_MODEL=hdfs:///user/hadoop/adsb/runs/rf-egll-20261129T142319Z/models/RF-Multi
phase=$1
[[ "$phase" == sample || "$phase" == full ]] || exit 2
[[ $(hdfs getconf -confKey dfs.client.use.datanode.hostname) == true ]]
curl --max-time 5 -fsS http://localhost:8080/json/ | "$PYSPARK_PYTHON" -c 'import sys,json
d=json.load(sys.stdin)
free={w["host"]:w["coresfree"] for w in d["workers"] if w["state"]=="ALIVE" and w["memoryfree"]>=768}
print("Free worker cores",free)
if free!={"master":1,"slave01":1} or d["activeapps"]: sys.exit("Need both idle one-core workers")'
run=balance-$phase-$(date -u +%Y%m%dT%H%M%S)
root=/user/hadoop/adsb/recheck/$run
export ADSB_RUNS_ROOT=hdfs://$root
out=$PWD/checks/$run
events=$out/events
mkdir -p checks
mkdir "$out" "$events"
echo "$run" | tee "$out/run.txt"
if hdfs dfs -test -e "$root"; then echo "Output exists"; exit 1; fi
if [[ "$phase" == sample ]]; then
    src=/user/hadoop/adsb/recheck/rc-20261221T122452/sample/source
    export ADSB_TRAIN_N=3902 ADSB_VAL_N=3700
    mem=512m
else
    test -s sample.passed || { echo 'Check sample first'; exit 1; }
    src=$root/input/source
    export ADSB_TRAIN_N=353622 ADSB_VAL_N=75709
    mem=768m
    old=/user/hadoop/adsb/runs/multisource-20261205T162632Z/source
    hdfs dfs -du -s -h "$old"
    hdfs dfs -mkdir -p "$root/input"
    hdfs dfs -Ddfs.replication=2 -cp "$old" "$src"
    timeout 180s hdfs dfs -setrep -w 2 "$src"
fi
export ADSB_TRAIN_SOURCE=hdfs://$src
hdfs fsck "$src" -files -blocks -locations > "$out/input.fsck"
awk '/Live_repl=/ {n++; if ($0 !~ /Live_repl=2([^0-9]|$)/ || $0 !~ /192[.]168[.]0[.]226:9866/ || $0 !~ /1[.]95[.]67[.]205:9866/) bad++}
     /Status: HEALTHY/ {healthy=1}
     END {print "Blocks",n+0,"unexpected",bad+0; exit !(healthy && n>=2 && !bad)}' "$out/input.fsck"
date -Is
rc=0
spark-submit \
  --master spark://master:7077 --deploy-mode client \
  --total-executor-cores 2 --executor-cores 1 --executor-memory "$mem" --driver-memory 512m \
  --conf spark.dynamicAllocation.enabled=false --conf spark.speculation=false \
  --conf spark.driver.host=master --conf spark.driver.bindAddress=192.168.0.226 \
  --conf spark.driver.port=47000 --conf spark.blockManager.port=47111 \
  --conf spark.driver.blockManager.port=47112 --conf spark.port.maxRetries=0 \
  --conf spark.hadoop.dfs.client.use.datanode.hostname=true \
  --conf "spark.driver.extraClassPath=$HADOOP_CONF_DIR" \
  --conf "spark.executor.extraClassPath=$HADOOP_CONF_DIR" \
  --conf "spark.executorEnv.HADOOP_CONF_DIR=$HADOOP_CONF_DIR" \
  --conf "spark.executorEnv.PYSPARK_PYTHON=$PYSPARK_PYTHON" \
  --conf spark.locality.wait.node=0s --conf spark.sql.shuffle.partitions=8 --conf spark.sql.adaptive.enabled=false \
  --conf spark.sql.files.maxPartitionBytes=8388608 --conf spark.sql.files.openCostInBytes=8388608 \
  --conf spark.sql.parquet.columnarReaderBatchSize=256 \
  --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=file://$events" \
  --conf spark.eventLog.compress=false --conf spark.eventLog.rolling.enabled=false \
  train.py input "$run" 2>&1 | tee "$out/$phase.log" || rc=$?
echo "$rc" | tee "$out/$phase.exit"
date -Is
if (( rc != 0 )); then exit "$rc"; fi

files=("$events"/app-*)
[[ ${#files[@]} == 1 && ${files[0]} != *.inprogress ]]
for model in Multi-RF Balanced-RF; do
    hdfs dfs -test -d "$ADSB_RUNS_ROOT/$run/models/$model/metadata"
    hdfs dfs -test -e "$ADSB_RUNS_ROOT/$run/validation/$model/_SUCCESS"
done
test -s "outputs/$run/thresholds.json"
test -s "outputs/$run/validation_metrics.csv"
"$PYSPARK_PYTHON" audit_rf_events.py "${files[0]}" "$run" | tee "$out/fit.audit"
"$PYSPARK_PYTHON" balance.py "${files[0]}" "$run" "$ADSB_TRAIN_N" "$out/tasks.csv" | tee "$out/balance.txt"
echo "$run" > "$phase.passed"
