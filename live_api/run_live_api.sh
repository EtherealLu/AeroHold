#!/bin/bash
ADSB_DRIVER_HOST=${ADSB_DRIVER_HOST:-$(hostname)}
ADSB_DRIVER_BIND=${ADSB_DRIVER_BIND:-$(hostname -I | awk '{print $1}')}
export ADSB_HOME="${ADSB_HOME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
# API 采集 -> HDFS -> Spark 清洗 -> 冻结 RF 推理 -> 候选事件与图
#   bash run_live_api.sh collect 150   # 后台采集 150 分钟（立即返回）
#   bash run_live_api.sh process       # 采集够了以后（可以采集中途就跑）处理当前已采到的数据
set -eo pipefail
if [[ -f /etc/profile.d/bigdata.sh ]]; then source /etc/profile.d/bigdata.sh; fi
cd -- "$ADSB_HOME" || exit 1

LIVE="${ADSB_HOME}/live_api"
PY=${LIVE_PY:-${ADSB_HOME}/.venvs/adsb-ml/bin/python}
export PYSPARK_PYTHON=$PY
export PYSPARK_DRIVER_PYTHON=$PY
MASTER_IP=${MASTER_IP:-$ADSB_DRIVER_BIND}
DRIVER_PORT=${DRIVER_PORT:-47000}

check_python_deps() {
    if ! "$PY" -c "import pyspark, numpy, pandas, matplotlib, pyarrow" 2>/dev/null; then
        echo "$PY 缺少 pyspark/numpy/pandas/matplotlib/pyarrow，请先在本环境安装" >&2
        exit 1
    fi
    spark-submit --version >/dev/null 2>&1 || {
        echo "spark-submit 不可用，请先 source /etc/profile.d/bigdata.sh" >&2; exit 1; }
}

case "${1:?collect|process}" in
collect)
    mkdir -p "$LIVE/raw"
    nohup "$PY" "$LIVE/collect_adsb_live.py" "$LIVE/raw" --minutes "${2:-150}" --interval 5 \
        > "$LIVE/collect.log" 2>&1 &
    echo "collector pid $!  (tail -f $LIVE/collect.log)"
    ;;
process)
    check_python_deps
    RUN=live-$(date -u +%Y%m%dT%H%M%SZ)
    OUT=outputs/$RUN
    mkdir -p "$OUT"
    echo "RUN=$RUN"
    echo "1. raw snapshots"; ls -lh "$LIVE/raw"; wc -l "$LIVE"/raw/snapshots_*.jsonl
    echo "2. JSONL -> arrival trajectories"
    "$PY" "$LIVE/live_to_parquet.py" "$LIVE/raw" "$OUT/live_egll.parquet" | tee "$OUT/convert.log"
    echo "3. upload to HDFS"
    hdfs dfs -mkdir -p "/user/hadoop/adsb/live/$RUN"
    hdfs dfs -put -f "$OUT/live_egll.parquet" "/user/hadoop/adsb/live/$RUN/"
    hdfs dfs -ls -h "/user/hadoop/adsb/live/$RUN"
    SUBMIT=(spark-submit --master ${LIVE_MASTER:-spark://master:7077}
        --total-executor-cores 2 --executor-cores 1 --executor-memory 768m --driver-memory 768m
        --conf spark.driver.host=$ADSB_DRIVER_HOST --conf spark.driver.bindAddress=$MASTER_IP
        --conf spark.driver.port=$DRIVER_PORT --conf spark.driver.blockManager.port=$((DRIVER_PORT+1))
        --conf spark.blockManager.port=47111 --conf spark.port.maxRetries=0
        --conf spark.hadoop.dfs.client.use.datanode.hostname=true
        --conf spark.sql.shuffle.partitions=16)
    echo "4. Spark cleaning"
    "${SUBMIT[@]}" "$LIVE/live_prepare.py" --input "hdfs:///user/hadoop/adsb/live/$RUN/live_egll.parquet" \
        --output "hdfs:///user/hadoop/adsb/runs/$RUN-prepared" 2>&1 | grep -v " INFO " | tee "$OUT/prepare.log"
    echo "5. frozen RF inference (threshold ${ADSB_RF_THRESHOLD:-0.46})"
    "${SUBMIT[@]}" --py-files "$ADSB_HOME/pipeline/features/geometry_features_batch.py" "$LIVE/infer_unlabelled.py" "hdfs:///user/hadoop/adsb/runs/$RUN-prepared" "$RUN-infer" \
        2>&1 | grep -v " INFO " | tee "$OUT/infer.log"
    echo "6. candidate events + figure"
    "${SUBMIT[@]}" "$LIVE/live_events.py" --prepared "hdfs:///user/hadoop/adsb/runs/$RUN-prepared" \
        --run "$RUN-infer" --out "$OUT" 2>&1 | grep -v " INFO " | tee "$OUT/events.log"
    "$PY" "$LIVE/export_live_screen.py" "$OUT" "$LIVE/raw"
    ls -lh "$OUT"
    echo "LIVE_PIPELINE_DONE $RUN"
    ;;
esac
