#!/usr/bin/env bash
# Kill two active stages at once and verify recovery with two standbys.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model=${1:-$root/models/model.gguf}
coordinator=${COORDINATOR:-$root/build/shard-coordinator}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
layers=${LAYERS:-22}
prompt=${PROMPT:-The capital of France is}

if [[ ! -f "$certs/worker-six.crt" ]]; then
    bash "$root/scripts/generate-dev-certs.sh" "$certs"
fi

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

start() {
    local port=$1 range=$2 name=$3
    "$worker" --model "$model" --model-layers "$layers" --layers "$range" \
        --listen "127.0.0.1:$port" --coordinator 127.0.0.1:9960 --threads 2 \
        --cert "$certs/$name.crt" --key "$certs/$name.key" --ca "$certs/ca.crt" \
        >"$certs/multi-$name.log" 2>&1 &
    pids+=($!)
}

start 9961 0-7 worker-one
start 9965 0-7 worker-five
start 9962 8-14 worker-two
start 9966 8-14 worker-six
start 9963 15-21 worker-three

sleep 20
# worker-five and worker-six are the active stage 0 and stage 1 replicas.
(sleep 5; kill -9 "${pids[1]}" "${pids[3]}" 2>/dev/null || true) &
{
    sleep 3
    echo "topology $layers"
    echo "pipeline $layers 8 $prompt"
    sleep 45
    echo quit
} | timeout 80 "$coordinator" --listen 127.0.0.1:9960 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60
