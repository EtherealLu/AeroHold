#!/usr/bin/env bash
# One run owns its input, checkpoint and web process. Ctrl+C stops this run.
set -euo pipefail
cd -- "$(dirname "$0")/.."
mode=${1:-live}
minutes=${2:-10}
port=${AEROHOLD_PORT:-8766}
case "$mode" in
    live|replay) ;;
    *) echo "Usage: bash live_api/run_monitor.sh live [minutes] | replay [speedup]" >&2; exit 2 ;;
esac
command -v spark-submit >/dev/null || { echo "spark-submit is required" >&2; exit 1; }
py=${PYSPARK_PYTHON:-python3}
mkdir -p outputs
session=$(mktemp -d "$PWD/outputs/stream-XXXXXXXX")
export AEROHOLD_STREAM_DIR="$session/output"
mkdir "$session/input"
echo "Session: $session"
web= feeder= job=
stop_monitor(){
    for pid in "$feeder" "$job" "$web"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
}
trap stop_monitor EXIT
trap 'exit 130' INT TERM
"$py" -u viz/serve_aerohold.py "${ADSB_FULL_DIR:-outputs/full-egll-20261129T153410Z}" "$port" >"$session/web.log" 2>&1 &
web=$!
sleep 1
kill -0 "$web" 2>/dev/null || { cat "$session/web.log"; exit 1; }
echo "http://127.0.0.1:$port/stream.html"
spark-submit --master 'local[2]' --driver-memory 512m --conf spark.ui.enabled=false \
    --conf spark.driver.host=127.0.0.1 --conf spark.driver.bindAddress=127.0.0.1 \
    live_api/stream_detect.py "file://$session/input" "$AEROHOLD_STREAM_DIR" >"$session/stream.log" 2>&1 &
job=$!
if [[ "$mode" == live ]]; then
    args=(live "$session/input" --interval 10 --minutes "$minutes")
else
    args=(replay "${AEROHOLD_RAW:-live_api/raw}" "$session/input" --speedup "${2:-6}")
fi
"$py" -u live_api/stream_feeder.py "${args[@]}" >"$session/feed.log" 2>&1 &
feeder=$!
while kill -0 "$feeder" 2>/dev/null; do
    kill -0 "$job" 2>/dev/null || { tail -n 25 "$session/stream.log"; exit 1; }
    sleep 5
    tail -n 1 "$session/feed.log"
    tail -n 1 "$session/stream.log"
done
wait "$feeder" || { tail -n 5 "$session/feed.log"; exit 1; }
feeder=
echo "Input finished. Leave this terminal open for the last batches. Ctrl+C to stop."
wait "$job"
