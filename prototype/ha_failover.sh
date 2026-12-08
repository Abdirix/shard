#!/usr/bin/env bash
# Start an active coordinator and a standby, kill the active mid-generation,
# and verify the standby takes over and resumes the journaled session.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model=${1:-$root/models/model.gguf}
coordinator=${COORDINATOR:-$root/build/shard-coordinator}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
journal=${JOURNAL:-$root/.cache/ha-journal.log}
lock=${HA_LOCK:-$root/.cache/ha.lock}
layers=${LAYERS:-22}
prompt=${PROMPT:-The capital of France is}
rm -f "$journal" "$lock"

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

start_worker() {
    local port=$1 range=$2 name=$3
    "$worker" --model "$model" --model-layers "$layers" --layers "$range" \
        --listen "127.0.0.1:$port" --coordinator 127.0.0.1:9990 \
        --threads 2 --heartbeat 3 \
        --cert "$certs/$name.crt" --key "$certs/$name.key" --ca "$certs/ca.crt" \
        >"$certs/ha-$name.log" 2>&1 &
    pids+=($!)
}

start_worker 9991 0-10 worker-one
start_worker 9992 11-21 worker-two
sleep 10

{
    sleep 1
    echo "pipeline $layers 8 $prompt"
    sleep 30
} | "$coordinator" --listen 127.0.0.1:9990 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60 \
    --session-journal "$journal" --ha-lock "$lock" \
    >"$certs/ha-active.log" 2>&1 &
active_pid=$!
pids+=("$active_pid")

sleep 1
"$coordinator" --listen 127.0.0.1:9990 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60 \
    --session-journal "$journal" --ha-lock "$lock" --standby \
    </dev/null >"$certs/ha-standby.log" 2>&1 &
standby_pid=$!
pids+=("$standby_pid")

sleep 2
kill -9 "$active_pid" 2>/dev/null || true
sleep 20
echo "journal:"
tail -5 "$journal"
echo "standby:"
grep -E "standby|resuming|finished|Paris|2\\. B\\.|ERROR" "$certs/ha-standby.log" | tail -12
