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
- `infer MAX_TOKENS PROMPT` runs one pipeline job and returns its response;
  `stream MAX_TOKENS PROMPT` emits UTF-8 chunks as the last stage produces them.
  One pipeline is active at a time and additional jobs queue; `cancel JOB_ID`
  stops queued or running pipeline jobs.
- Workers may advertise a pipeline stage with
  `--model-layers N --layers FIRST-LAST`; `plan LAYERS [MODEL]` prints the
  resulting layer plan, and `partition LAYERS MAX_TOKENS PROMPT` runs the stages
  in order.
- Partition plans carry a revision. When a stage fails, the coordinator removes
  it, re-splits the remaining workers, increments the revision, and replays the
  prompt on the new topology.
- The prototype `pipeline` command runs real hidden-state stages: each worker
  executes only its layer range, and activations cross the network. `partition`
  remains a text-based topology simulation.
- Workers keep bounded KV checkpoint metadata and answer `CACHE_CHECKPOINT` and
  `RESUME_REQUEST` frames.
- Hybrid plans combine pipeline stages with interchangeable replicas;
  `hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]` spreads a prompt batch
  across replicas and prints each result.
- `stats` reports job totals, average queue wait, and average runtime.

### Key Goals

- Make real layer pipelining the primary execution path: each stage owns a
  contiguous layer range and forwards hidden states over the network, not text.
- Make stage failure recoverable: active/standby replicas, KV checkpoint and
  restore, deterministic replay, and no duplicated output.
- Make coordinator failure recoverable: a durable journal, `sessions`/`resume`,
  and a standby coordinator that takes over through an HA lock.
- Shard memory with the compute: each stage loads only its layer tensors and KV
  cache, while global tensors are minimized.
- Keep the transport and scheduler explicit: framed binary protocol, mutual TLS
  on a private LAN, bounded queues, and clear topology/ownership rules.
- Support Llama-family [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  models through a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp)
  revision, with optional CUDA offload.
- Validate the same behavior across multiple physical hosts, not just loopback.

Shard is designed for a private LAN. The real `pipeline` path uses activation
handoff and KV checkpoint restore; the legacy `partition` path still forwards
text. Coordinator HA supports standby takeover with journal resume; transparent
client failover and Internet-facing hardening are out of scope.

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

Start one worker per layer range. For a 22-layer model split in half:

```bash
nix run path:.#worker -- \
  --model /path/to/model.gguf \
  --model-layers 22 --layers 0-10 \
  --listen 0.0.0.0:9001 \
  --coordinator 192.168.1.10:9000 \
  --cert certs/worker-one.crt \
  --key certs/worker-one.key \
  --ca certs/ca.crt

nix run path:.#worker -- \
  --model /path/to/model.gguf \
  --model-layers 22 --layers 11-21 \
  --listen 0.0.0.0:9002 \
  --coordinator 192.168.1.10:9000 \
  --cert certs/worker-two.crt \
  --key certs/worker-two.key \
  --ca certs/ca.crt
```

The coordinator's primary commands are `infer`, `stream`, `pipeline`,
`pipeline-batch`, `topology`, `sessions`, `resume`, `jobs`, `stats`, `cancel`,
`help`, and `quit`. `infer` and `stream` run the real hidden-state pipeline and
queue behind one active pipeline. Open the coordinator registration port and
each worker callback port only on the private network.

`partition`, `hybrid`, and `plan` remain available as legacy commands but are
hidden from the default help; use `help legacy` to list them.

### Single-worker baseline

For the old single-worker path, start the coordinator with
`--execution worker` and a worker without `--model-layers`. `infer` and `stream`
then use that worker instead of a pipeline. This mode is a compatibility
baseline, not the default.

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

## Layer pipelining

Real layer pipelining is the primary execution path. Each worker loads only its
own layer range, the first stage tokenizes, intermediate stages exchange hidden
states, and the last stage samples. `infer` and `stream` submit pipeline jobs;
`pipeline` runs one synchronously, and `pipeline-batch` runs an explicit
concurrent batch (an override of the default one-active pipeline). `partition`
remains the older text-based simulation.

The build applies `patches/llama-pipeline.patch` to a writable copy of the
configured llama.cpp tree automatically:

```bash
export LLAMA_CPP_SOURCE=/path/to/pinned/llama.cpp
cmake -S . -B build-pipeline -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_SOURCE="$LLAMA_CPP_SOURCE"
cmake --build build-pipeline --target shard-worker
```

Start workers with explicit layer ranges:

```bash
# stage 0: layers 0-10 of a 22-layer model
./build-pipeline/shard-worker --model model.gguf \
  --model-layers 22 --layers 0-10 \
  --listen 0.0.0.0:9001 --coordinator 192.168.1.10:9000 \
  --cert certs/worker-one.crt --key certs/worker-one.key --ca certs/ca.crt

# stage 1: layers 11-21
./build-pipeline/shard-worker --model model.gguf \
  --model-layers 22 --layers 11-21 \
  --listen 0.0.0.0:9002 --coordinator 192.168.1.10:9000 \
  --cert certs/worker-two.crt --key certs/worker-two.key --ca certs/ca.crt
```

Then run:

```
infer 8 The capital of France is
stream 8 The capital of France is
topology 22
pipeline 22 8 The capital of France is
pipeline-batch 2 22 8 The capital of France is;The capital of Germany is
```

`pipeline-batch` runs concurrent requests so stages overlap. A single request
cannot overlap tokens: token `t+1` needs the token sampled after token `t`
crosses the last stage.

Workers with the same layer range are treated as active/standby replicas. The
coordinator checkpoints KV state every second token. If a stage fails, it
promotes a standby, restores the checkpoint, and replays at most one token;
replayed tokens are not emitted again. If restore fails it falls back to
prompt-prefix replay. See
[docs/fault-tolerance.md](docs/fault-tolerance.md) for the recovery model and
[docs/pipeline-validation.md](docs/pipeline-validation.md) for measured
correctness and memory results.

Start the coordinator with `--session-journal FILE` to persist pipeline prompts
and generated tokens. After a coordinator restart, `sessions` lists interrupted
work and `resume SESSION_ID` continues it. Add `--ha-lock FILE` for a durable
standby: a second coordinator started with `--standby` takes over the lock and
automatically resumes interrupted sessions when the active process dies.

Current limits: Llama-family models only, float32 activations, a coordinator
relay between stages, and global tensors such as the token embedding still load
on every stage. See [docs/multi-host-validation.md](docs/multi-host-validation.md)
for the physical two-host procedure.

See [docs/validation.md](docs/validation.md) for the two-machine validation test.
