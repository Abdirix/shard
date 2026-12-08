# Container workers

The compose topology runs one coordinator and two CPU workers on the same
container network. Workers register the address the coordinator observed, so
the coordinator connects back over the compose network rather than through a
published host port. A separate CUDA worker image is available for hosts with
an NVIDIA GPU.

## Build and run

```bash
# Certificates and a model must exist on the host.
nix run path:.#generate-certs -- certs
mkdir -p models
cp /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf models/model.gguf

docker compose -f docker/docker-compose.yml up --build
```

Set `SHARD_MODEL_DIR` if the model lives elsewhere:

```bash
SHARD_MODEL_DIR=/srv/models docker compose -f docker/docker-compose.yml up --build
```

## Notes

- The image builds llama.cpp at the revision pinned in `flake.nix`
  (`LLAMA_CPP_REF` defaults to `b9190`). Rebuild when the pin changes.
- `--slots N` creates N llama.cpp contexts sharing one loaded model, so memory
  grows with the slot count. Keep `--slots 1` on memory-constrained hosts.
- For a V4 pipeline stage, add `--model-layers 24 --layers FIRST-LAST` to the
  worker command and give each container a different, contiguous range.
- V5 recovery re-splits the surviving stage containers after a failure. Keep at
  least two stage workers running so a revision can be rebuilt without restarting
  the coordinator.
- V6 hybrid runs need a worker count divisible by the replica count. Give each
  replica the same layer range and scale the compose service to the desired
  replica count.
- Certificates mount read-only at `/certs`; keys must not be baked into an
  image.
- The coordinator port is published for local console access. Worker callback
  ports stay on the compose network.
- This is still a private-LAN deployment; do not expose the coordinator port to
  the Internet.

## CUDA worker image

`Dockerfile.worker` remains the default CPU image. `Dockerfile.worker.cuda`
builds the same worker with CUDA offload enabled for Blackwell (`sm_120`).

The host needs an NVIDIA driver and the NVIDIA Container Toolkit. Build once and
push the image to a registry rather than rebuilding it on every worker:

```bash
docker build -f docker/Dockerfile.worker.cuda -t shard-worker-cuda .
docker run --gpus all --network host \
  -v /srv/models:/models:ro \
  -v "$PWD/certs:/certs:ro" \
  shard-worker-cuda \
  --model /models/model.gguf \
  --coordinator 192.168.1.10:9000 \
  --listen 0.0.0.0:9001 \
  --gpu-layers all \
  --cert /certs/worker-one.crt \
  --key /certs/worker-one.key \
  --ca /certs/ca.crt
```

`--gpu-layers 0` keeps CPU execution even in the CUDA image. Certificates and
models stay mounted read-only and are never baked into the image. See the
[GPU validation checklist](../docs/gpu-validation.md) before publishing GPU
numbers.
