# Shard

Shard is a small distributed inference runtime for sending GGUF model requests
to workers on other machines. It keeps the protocol and scheduling logic
explicit so the system can grow into a dedicated inference scheduler.

Workers run on CPU by default; an optional CUDA build can offload model layers
to an NVIDIA GPU.

## Capabilities

- Mutual TLS authenticates coordinator and worker connections; workers register
  their model, context size, slot count, and streaming support.
- The coordinator places jobs on the least-loaded compatible worker using
  advertised capacity and model/context limits.
- Requests wait in a bounded queue (`--queue-limit`) instead of failing when all
  workers are busy; a worker with `--slots N` serves up to N requests
  concurrently over one loaded model.
- `infer MAX_TOKENS PROMPT` returns one response; `stream MAX_TOKENS PROMPT`
  delivers UTF-8 token chunks as they are generated, and `cancel JOB_ID` stops
  queued or running work.
- Workers may advertise a pipeline stage with
  `--model-layers N --layers FIRST-LAST`; `plan LAYERS [MODEL]` prints the
  resulting layer plan, and `partition LAYERS MAX_TOKENS PROMPT` runs the stages
  in order.
- Partition plans carry a revision. When a stage fails, the coordinator removes
  it, re-splits the remaining workers, increments the revision, and replays the
  prompt on the new topology.
- Workers keep bounded KV checkpoint metadata and answer `CACHE_CHECKPOINT` and
  `RESUME_REQUEST` frames.
- Hybrid plans combine pipeline stages with interchangeable replicas;
  `hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]` spreads a prompt batch
  across replicas and prints each result.
- `stats` reports job totals, average queue wait, and average runtime.

Shard is designed for a private LAN. Stage handoff still forwards text rather
than activations, KV recovery replays prompts rather than restoring cache
pages, and Internet-facing hardening is out of scope.

## Build and test

```bash
nix develop path:.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The Nix package and apps can also be built with `nix build path:.`.

The default CMake and Nix builds are CPU-only. A CUDA worker build is described
under [GPU offload (optional)](#gpu-offload-optional).

## Run

Generate development certificates. Keep the CA and private keys out of Git.

```bash
nix run path:.#generate-certs -- certs
```

Start the coordinator on the machine workers can reach:

```bash
nix run path:.#coordinator -- \
  --listen 0.0.0.0:9000 \
  --cert certs/shard-coordinator.crt \
  --key certs/shard-coordinator.key \
  --ca certs/ca.crt
```

Start a worker, replacing the coordinator address and model path:

```bash
nix run path:.#worker -- \
  --model /path/to/model.gguf \
  --listen 0.0.0.0:9001 \
  --coordinator 192.168.1.10:9000 \
  --cert certs/worker-one.crt \
  --key certs/worker-one.key \
  --ca certs/ca.crt
```

The coordinator accepts `workers`, `infer MAX_TOKENS PROMPT`,
`stream MAX_TOKENS PROMPT`, `cancel JOB_ID`, `jobs`, `help`, and `quit`. Open the
coordinator registration port and each worker callback port only on the private
network. `stream` prints tokens as they arrive; `infer` keeps the original
single-response behavior and still works with legacy workers.

### Lifecycle controls

- Workers re-register every `--heartbeat` seconds (default 30) so the
  coordinator can detect missing workers.
- The coordinator prunes workers whose last registration is older than
  `--lease` seconds. It is disabled by default (`0`) so coordinators can still
  run older workers that do not send heartbeats.
- `--connect-timeout SECONDS` bounds how long a job waits to reach a worker
  (default 10); `--timeout` still bounds the inference exchange.
- `--retries N` moves a job to another ready worker when the first worker
  cannot be reached *before* the request is written (default 1).
- `--job-history N` caps retained job records (default 1000; running jobs are
  never evicted).
- `--queue-limit N` caps waiting jobs (default 64). Submit returns once the job
  is queued; `jobs` shows `queued`, `running`, `succeeded`, `failed`, or
  `cancelled`.
- `--slots N` (worker) creates N inference contexts over one model. Advertised
  capacity drives placement; jobs beyond total capacity wait in the queue.
- `docker compose -f docker/docker-compose.yml up --build` runs the same
  topology in containers (see [docker/README.md](docker/README.md)).

## GPU offload (optional)

The default build runs entirely on the CPU. A worker built with CUDA can offload
model layers to an NVIDIA GPU:

```bash
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSHARD_ENABLE_CUDA=ON \
  -DLLAMA_CPP_SOURCE=/path/to/llama.cpp
cmake --build build-cuda --target shard-worker
```

Start the worker with `--gpu-layers all` to offload every layer, or pass a layer
count. Use the CUDA build directory, since the default Nix package is CPU-only:

```bash
./build-cuda/shard-worker \
  --model /path/to/model.gguf \
  --coordinator 192.168.1.10:9000 \
  --gpu-layers all \
  --cert certs/worker-one.crt \
  --key certs/worker-one.key \
  --ca certs/ca.crt
```

`--gpu-layers 0` is the default and keeps CPU execution. CUDA 12.8 or newer is
required for Blackwell GPUs (`sm_120`). Each `--slots` context allocates its own
KV cache, so raise slots only after checking VRAM with `nvidia-smi`. If a
CPU-only build is asked to offload layers, the worker exits with a clear error
instead of silently falling back.

A CUDA worker image is available as `docker/Dockerfile.worker.cuda`. It requires
the NVIDIA driver and NVIDIA Container Toolkit on the host:

```bash
docker build -f docker/Dockerfile.worker.cuda -t shard-worker-cuda .
docker run --gpus all --network host \
  -v /srv/models:/models:ro -v "$PWD/certs:/certs:ro" \
  shard-worker-cuda --model /models/model.gguf \
  --coordinator 192.168.1.10:9000 --gpu-layers all
```

GPU execution is validated separately. All automated tests and the current
benchmark workflow run on CPU; see [docs/gpu-validation.md](docs/gpu-validation.md)
for the manual GPU checklist.

See [docs/validation.md](docs/validation.md) for the two-machine validation test.
