#!/usr/bin/env bash
set -eo pipefail
source /etc/profile.d/bigdata.sh
set -u
cd -- "$(dirname "$0")"
sha256sum -c SHA256SUMS
export HADOOP_CONF_DIR=/usr/local/hadoop/etc/hadoop-02b
export PYSPARK_PYTHON=/home/hadoop/.venvs/adsb-ml/bin/python
export PYSPARK_DRIVER_PYTHON=$PYSPARK_PYTHON
[[ $(id -un) == hadoop && $(hostname -s) == master ]]
[[ $(hdfs getconf -confKey dfs.client.use.datanode.hostname) == true ]]
src=${1:-/user/hadoop/adsb/recheck/mr-20261221T134646/input}
id=rdd-count-$(date -u +%Y%m%dT%H%M%S)
dst=/user/hadoop/adsb/recheck/$id/result
out=$PWD/$id
events=$out/events
mkdir "$out" "$events"
echo "$out"
curl --max-time 6 -fsS http://localhost:8080/json/ > "$out/workers.json"
"$PYSPARK_PYTHON" - "$out/workers.json" <<'PY'
import sys,json
s=json.load(open(sys.argv[1]))
ready={w["host"] for w in s["workers"] if w["state"]=="ALIVE" and w["coresfree"]>=1 and w["memoryfree"]>=512}
print("Ready workers",sorted(ready))
if ready!={"master","slave01"} or s["activeapps"]: sys.exit("Check both idle workers")
PY
hdfs dfs -ls "$src" | tee "$out/inputs.txt"
hdfs fsck "$src" -files -blocks -locations > "$out/input.fsck"
grep 'Status: HEALTHY' "$out/input.fsck"
if hdfs dfs -test -e "$dst"; then echo "Output exists"; exit 1; fi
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
  --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=file://$events" \
  --conf spark.eventLog.compress=false --conf spark.eventLog.rolling.enabled=false \
  --conf spark.scheduler.minRegisteredResourcesRatio=1.0 \
  --conf spark.locality.wait.node=0s \
  count_labels.py "$src" "$dst" 2>&1 | tee "$out/spark.log" || rc=$?
echo "$rc" | tee "$out/spark.exit"
if ((rc)); then exit "$rc"; fi
hdfs dfs -ls "$dst" | tee "$out/outputs.txt"
hdfs dfs -test -e "$dst/_SUCCESS"
hdfs dfs -cat "$dst/part-*" | LC_ALL=C sort | tee "$out/counts.tsv"
"$PYSPARK_PYTHON" check_output.py "$out" | tee "$out/audit.txt"
date -Is
