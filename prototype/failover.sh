#!/usr/bin/env bash
# Kill the active replica of one pipeline stage and verify replay failover.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
stage=${1:?usage: failover.sh STAGE [MODEL]}
model=${2:-$root/models/model.gguf}
coordinator=${COORDINATOR:-$root/build/shard-coordinator}
worker=${WORKER:-$root/build-pipeline/shard-worker}
certs=${CERTS:-$root/.cache/certs}
layers=${LAYERS:-22}
prompt=${PROMPT:-The capital of France is}

case "$stage" in
    0) ranges=(0-7 8-14 15-21 0-7) ;;
    1) ranges=(0-7 8-14 15-21 8-14) ;;
    2) ranges=(0-7 8-14 15-21 15-21) ;;
    *) echo "stage must be 0, 1, or 2" >&2; exit 2 ;;
esac

if [[ ! -f "$certs/worker-four.crt" ]]; then
    bash "$root/scripts/generate-dev-certs.sh" "$certs"
fi

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

names=(worker-one worker-two worker-three worker-four)
ports=(9901 9902 9903 9904)
for index in 0 1 2 3; do
    "$worker" --model "$model" --model-layers "$layers" --layers "${ranges[$index]}" \
        --listen "127.0.0.1:${ports[$index]}" --coordinator 127.0.0.1:9900 \
        --threads 2 \
        --cert "$certs/${names[$index]}.crt" \
        --key "$certs/${names[$index]}.key" \
        --ca "$certs/ca.crt" \
        >"$certs/failover-${names[$index]}.log" 2>&1 &
    pids+=($!)
done

sleep 10
# worker-four is the active replica for the requested stage.
kill_target=${pids[3]}
(sleep 5; kill -9 "$kill_target" 2>/dev/null || true) &
{
    sleep 3
    echo "topology $layers"
    echo "pipeline $layers 8 $prompt"
    sleep 35
    echo quit
} | timeout 70 "$coordinator" --listen 127.0.0.1:9900 \
    --cert "$certs/shard-coordinator.crt" \
    --key "$certs/shard-coordinator.key" \
    --ca "$certs/ca.crt" --timeout 60
