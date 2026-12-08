#!/usr/bin/env bash
# Measure resident memory for a full-model worker versus split pipeline stages.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
model=${1:-$root/models/model.gguf}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
layers=${LAYERS:-22}
split=${SPLIT:-11}

if [[ ! -f "$certs/worker-two.crt" ]]; then
    bash "$root/scripts/generate-dev-certs.sh" "$certs"
fi

measure() {
    local name=$1 port=$2 range=$3 cert=$4
    "$worker" --model "$model" --model-layers "$layers" --layers "$range" \
        --listen "127.0.0.1:$port" --coordinator 127.0.0.1:9999 --threads 2 \
        --cert "$certs/$cert.crt" --key "$certs/$cert.key" --ca "$certs/ca.crt" \
        >"$certs/rss-$name.log" 2>&1 &
    local pid=$!
    sleep 6
    echo "$name layers=$range rss_kb=$(awk '/VmRSS/{print $2}' "/proc/$pid/status")"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

measure full 9101 "0-$((layers - 1))" worker-one
measure first 9102 "0-$((split - 1))" worker-one
measure second 9103 "$split-$((layers - 1))" worker-two
