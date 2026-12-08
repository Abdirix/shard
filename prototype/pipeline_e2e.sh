#!/usr/bin/env bash
# Two-stage real layer pipeline over loopback.
# Run from a shell where the patched worker and coordinator are built.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model=${1:-$root/models/model.gguf}
coordinator=${COORDINATOR:-$root/build/shard-coordinator}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
layers=${LAYERS:-22}
split=${SPLIT:-11}
prompt=${PROMPT:-The capital of France is}

if [[ ! -f "$certs/worker-two.crt" ]]; then
    bash "$root/scripts/generate-dev-certs.sh" "$certs"
fi

first_last=$((split - 1))
second_first=$split
second_last=$((layers - 1))

cleanup() {
    kill "${worker_one:-0}" "${worker_two:-0}" 2>/dev/null || true
    wait "${worker_one:-0}" "${worker_two:-0}" 2>/dev/null || true
}
trap cleanup EXIT

"$worker" --model "$model" --model-layers "$layers" --layers "0-$first_last" \
    --listen 127.0.0.1:9001 --coordinator 127.0.0.1:9000 --threads 2 \
    --cert "$certs/worker-one.crt" --key "$certs/worker-one.key" --ca "$certs/ca.crt" \
    >"$certs/worker-one.log" 2>&1 &
worker_one=$!
"$worker" --model "$model" --model-layers "$layers" --layers "$second_first-$second_last" \
    --listen 127.0.0.1:9002 --coordinator 127.0.0.1:9000 --threads 2 \
    --cert "$certs/worker-two.crt" --key "$certs/worker-two.key" --ca "$certs/ca.crt" \
    >"$certs/worker-two.log" 2>&1 &
worker_two=$!

sleep 4
{
    sleep 2
    echo workers
    echo "pipeline $layers 8 $prompt"
    sleep 20
    echo "pipeline-batch 2 $layers 8 $prompt;$prompt"
    sleep 25
    echo quit
} | timeout 90 "$coordinator" --listen 127.0.0.1:9000 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 300
