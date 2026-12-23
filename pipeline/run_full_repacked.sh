#!/usr/bin/env bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
# Run on the Huawei Cloud Spark submit host with HDFS and Spark already running.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

phase=${1:-}
scope=${2:-eglc}
case "$phase" in
  eglc|full) scope=$phase; phase=all ;;
  check|download|ingest|prepare|baseline|evidence) ;;
  *) printf 'Usage: bash %s eglc|full OR check|download|ingest|prepare|baseline|evidence [eglc|full]\n' "$0" >&2; exit 2 ;;
esac
case "$scope" in
  eglc) airports=(EGLC) ;;
  full) airports=(EGLC EIDW EGLL LFPG EHAM) ;;
  *) printf 'Unknown airport scope: %s\n' "$scope" >&2; exit 2 ;;
esac

master=${ADSB_SPARK_MASTER:-spark://master:7077}
master_ui=${ADSB_SPARK_MASTER_UI:-http://master:8080}
hdfs_root=${ADSB_HDFS_ROOT:-hdfs:///user/$(id -un)/adsb}
data_dir=${ADSB_DOWNLOAD_DIR:-$PWD/data}
if [[ "$phase" != all && "$phase" != download && -z "${ADSB_RUN_ID:-}" ]]; then
  printf 'Set ADSB_RUN_ID to the same value for all stages. See README.md.\n' >&2
  exit 2
fi
run_id=${ADSB_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  printf 'Invalid ADSB_RUN_ID. Use letters, digits, hyphens and underscores.\n' >&2
  exit 2
fi
run_dir="$hdfs_root/runs/$run_id"
raw_dir="$hdfs_root/raw_rg262144"
event_dir="$hdfs_root/spark-events"
log_dir="$PWD/outputs/$run_id"

case "$master" in
  spark://*) ;;
  *) printf 'This launcher requires a Spark Standalone Master URL (spark://...).\n' >&2; exit 2 ;;
esac
case "$hdfs_root" in
  hdfs://*) ;;
  *) printf 'ADSB_HDFS_ROOT must be an HDFS URI.\n' >&2; exit 2 ;;
esac
require_commands() {
  local tool
  for tool in "$@"; do
    command -v "$tool" > /dev/null || { printf 'Command unavailable: %s\n' "$tool" >&2; return 1; }
  done
}

check_cluster() {
  require_commands hdfs spark-submit curl python3
  curl -fsS --max-time 10 "${master_ui%/}/json/" > "$log_dir/spark-master.json"
  python3 - "$log_dir/spark-master.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    summary = json.load(stream)
workers = [worker for worker in summary.get("workers", []) if worker.get("state") == "ALIVE"]
if not workers:
    sys.exit("Spark Master has no ALIVE workers. Start the course cluster before submitting.")
print("ALIVE workers:", ", ".join(f"{worker['host']} ({worker['cores']} cores)" for worker in workers))
PY
  hdfs dfs -mkdir -p "$raw_dir" "$event_dir" "$run_dir"
  hdfs dfsadmin -report > "$log_dir/hdfs-report.txt" 2>&1 || true
  printf 'HDFS run: %s\nLocal log directory: %s\n' "$run_dir" "$log_dir"
}

declare -A asset=(
  [EGLC]=74006294-2a66-4b63-9e32-424da2f74201
  [EIDW]=94ec5814-6ee9-4cbc-88f2-ca5e1e0dfbf8
  [EGLL]=b40a8064-3b90-4416-8a32-842104b21e4d
  [LFPG]=0ad60c2d-a63d-446a-976f-d61fe262c144
  [EHAM]=901d842e-658c-40a6-98cc-64688a560f57
)
declare -A md5=(
  [EGLC]=a7ff695355759e72703f101a1e43298c
  [EIDW]=73cc3b882df958cc3b5de547740a5006
  [EGLL]=161470e4e93f088cead98178408aa8d1
  [LFPG]=9a2af398037fbfb66f16bf171ca7cf93
  [EHAM]=419ab7390ee0f3deb0d46fbeecc29c57
)

download_input() {
  local name=$1 url=$2 checksum=$3 digest=$4 path partial
  path="$data_dir/$name"
  partial="$path.partial"
  if [[ ! -f "$path" ]]; then
    wget --continue --tries=30 --timeout=60 --waitretry=5 --output-document="$partial" "$url"
    printf '%s  %s\n' "$digest" "$partial" | "$checksum" --check --strict
    mv -- "$partial" "$path"
  fi
  printf '%s  %s\n' "$digest" "$path" | "$checksum" --check --strict
}

upload_input() {
  local name=$1 checksum=$3 digest=$4 path remote actual
  path="$data_dir/$name"
  remote="$raw_dir/$name"
  printf '%s  %s\n' "$digest" "$path" | "$checksum" --check --strict
  if hdfs dfs -test -e "$remote"; then
    actual=$(hdfs dfs -cat "$remote" | "$checksum")
    if [[ "${actual%% *}" != "$digest" ]]; then
      printf 'Checksum mismatch in HDFS: %s\n' "$remote" >&2
      return 1
    fi
  else
    hdfs dfs -put "$path" "$remote"
  fi
  printf '%s %s %s\n' "$checksum" "$digest" "$remote" >> "$log_dir/input-checksums.txt"
}

handle_inputs() {
  local action=$1 airport
  local labels_url=https://raw.githubusercontent.com/xoolive/holding_patterns/main/data/hp_labels.parquet.gz
  local source_root=https://data.4tu.nl/file/4e042fbc-4f76-4f28-ac4b-a0120558ceba
  "$action" hp_labels.parquet "$labels_url" sha256sum d48fd0c82d0b47a0b4a56190ca645a9cd39b371f710e88db0d2715d683f761ff
  for airport in "${airports[@]}"; do
    "$action" "$airport.parquet" "$source_root/${asset[$airport]}" md5sum "${md5[$airport]}"
  done
}

download_data() {
  require_commands wget md5sum sha256sum
  mkdir -p -- "$data_dir"
  handle_inputs download_input | tee "$log_dir/download-checks.txt"
}

ingest_data() {
  require_commands hdfs md5sum sha256sum
  hdfs dfs -mkdir -p "$raw_dir"
  handle_inputs upload_input | tee "$log_dir/upload-checks.txt"
  hdfs dfs -ls -h "$raw_dir" | tee "$log_dir/hdfs-inputs.txt"
}

spark_args=(--master "$master" --deploy-mode client
  --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=$event_dir"
  --conf spark.eventLog.compress=false --conf spark.eventLog.rolling.enabled=false)

prepare_data() {
  check_cluster
  local airport
  local trajectory_args=()
  for airport in "${airports[@]}"; do
    trajectory_args+=(--trajectory "$airport=$raw_dir/$airport.parquet")
  done
  spark-submit --total-executor-cores 2 --executor-cores 1 --executor-memory 512m --driver-memory 512m --conf spark.sql.parquet.columnarReaderBatchSize=256 --conf spark.sql.files.maxPartitionBytes=33554432 --conf spark.driver.host=$ADSB_DRIVER_HOST --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} --conf spark.driver.port=47000 --conf spark.driver.blockManager.port=47001 --conf spark.blockManager.port=47111 --conf spark.port.maxRetries=0 --conf spark.hadoop.dfs.client.use.datanode.hostname=true "${spark_args[@]}" "$PWD/pipeline/ingest/prepare_adsb.py" "${trajectory_args[@]}" \
    --labels "$raw_dir/hp_labels.parquet" --output "$run_dir/prepared" \
    2>&1 | tee "$log_dir/prepare.log"
  hdfs dfs -cat "$run_dir/prepared/point_quality/part-*" | tee "$log_dir/point-quality.jsonl"
  hdfs dfs -cat "$run_dir/prepared/alignment_quality/part-*" | tee "$log_dir/alignment-quality.jsonl"
}

run_baseline() {
  check_cluster
  spark-submit --total-executor-cores 2 --executor-cores 1 --executor-memory 512m --driver-memory 512m --conf spark.sql.parquet.columnarReaderBatchSize=256 --conf spark.sql.files.maxPartitionBytes=33554432 --conf spark.driver.host=$ADSB_DRIVER_HOST --conf spark.driver.bindAddress=${MASTER_IP:-$ADSB_DRIVER_BIND} --conf spark.driver.port=47000 --conf spark.driver.blockManager.port=47001 --conf spark.blockManager.port=47111 --conf spark.port.maxRetries=0 --conf spark.hadoop.dfs.client.use.datanode.hostname=true "${spark_args[@]}" "$PWD/pipeline/models/rule_baseline.py" \
    --prepared "$run_dir/prepared" --output "$run_dir/rule" \
    2>&1 | tee "$log_dir/rule.log"
  hdfs dfs -cat "$run_dir/rule/metrics/part-*" | tee "$log_dir/rule-metrics.jsonl"
}

collect_evidence() {
  require_commands hdfs python3
  local job app_id
  for job in prepare rule; do
    app_id=$(sed -n 's/^ADSB_SPARK_APPLICATION_ID=//p' "$log_dir/$job.log" | head -n 1)
    if [[ ! "$app_id" =~ ^app-[0-9-]+$ ]]; then
      printf 'Missing Spark Standalone application ID in %s\n' "$log_dir/$job.log" >&2
      return 1
    fi
    hdfs dfs -cat "$event_dir/$app_id" | python3 -c '
import collections
import json
import sys

executors = {}
tasks_by_host = collections.Counter()
read_bytes_by_host = collections.Counter()
stages = set()
ended = False
for line in sys.stdin:
    event = json.loads(line)
    name = event["Event"]
    if name == "SparkListenerExecutorAdded":
        executors[event["Executor ID"]] = event["Executor Info"]["Host"]
    elif name == "SparkListenerTaskEnd" and event.get("Task End Reason", {}).get("Reason") == "Success":
        task = event["Task Info"]
        if task["Executor ID"] == "driver":
            continue
        host = task["Host"]
        tasks_by_host[host] += 1
        read_bytes_by_host[host] += event.get("Task Metrics", {}).get("Input Metrics", {}).get("Bytes Read", 0)
        stages.add(event["Stage ID"])
    elif name == "SparkListenerApplicationEnd":
        ended = True
if not ended or not tasks_by_host:
    sys.exit("Event log does not contain a completed application with successful executor tasks.")
print(json.dumps({"job": sys.argv[1], "application_id": sys.argv[2], "executors": executors,
                  "successful_tasks_by_host": tasks_by_host, "input_bytes_by_host": read_bytes_by_host,
                  "stages_with_successful_executor_tasks": len(stages)}, indent=2))
' "$job" "$app_id" | tee "$log_dir/$job-executors.json"
  done
}

mkdir -p -- "$log_dir"
case "$phase" in
  check) check_cluster ;;
  download) download_data ;;
  ingest) ingest_data ;;
  prepare) prepare_data ;;
  baseline) run_baseline ;;
  evidence) collect_evidence ;;
  all)
    check_cluster
    download_data
    ingest_data
    prepare_data
    run_baseline
    collect_evidence
    printf 'Completed cluster run: %s\n' "$run_dir"
    ;;
esac
