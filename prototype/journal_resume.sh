#!/usr/bin/env bash
# Kill the coordinator mid-generation, restart it, and resume the journaled
# session from its token prefix.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model=${1:-$root/models/model.gguf}
coordinator=${COORDINATOR:-$root/build/shard-coordinator}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
journal=${JOURNAL:-$root/.cache/session-journal.log}
layers=${LAYERS:-22}
prompt=${PROMPT:-The capital of France is}
rm -f "$journal"

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

start_workers() {
    "$worker" --model "$model" --model-layers "$layers" --layers "0-10" \
        --listen 127.0.0.1:9971 --coordinator 127.0.0.1:9970 --threads 2 \
        --cert "$certs/worker-one.crt" --key "$certs/worker-one.key" \
        --ca "$certs/ca.crt" >/dev/null 2>&1 &
    pids+=($!)
    "$worker" --model "$model" --model-layers "$layers" --layers "11-21" \
        --listen 127.0.0.1:9972 --coordinator 127.0.0.1:9970 --threads 2 \
        --cert "$certs/worker-two.crt" --key "$certs/worker-two.key" \
        --ca "$certs/ca.crt" >/dev/null 2>&1 &
    pids+=($!)
}

start_workers
sleep 10
{
    sleep 1
    echo "pipeline $layers 8 $prompt"
    sleep 20
} | "$coordinator" --listen 127.0.0.1:9970 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60 \
    --session-journal "$journal" >/dev/null 2>&1 &
coordinator_pid=$!
sleep 3
kill -9 "$coordinator_pid" 2>/dev/null || true
sleep 1
for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
pids=()

echo "journal after crash:"
cat "$journal"
start_workers
sleep 10
{
    sleep 2
    echo sessions
    echo "resume 1"
    sleep 30
    echo quit
} | timeout 60 "$coordinator" --listen 127.0.0.1:9970 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60 \
    --session-journal "$journal" | tail -10
