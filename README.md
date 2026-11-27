# Shard

Shard is a small distributed inference runtime for sending GGUF model requests
to workers on other machines. It keeps the protocol and scheduling logic
explicit so the system can grow into a dedicated inference scheduler.

## V6

- Hybrid plans combine pipeline stages with interchangeable replicas, so each
  stage can serve several prompts concurrently.
- `hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]` spreads a prompt batch
  across replicas and prints each result.
- A connection pool reuses idle TCP sockets between jobs to cut setup cost.
- `stats` reports job totals, average queue wait, and average runtime.
- Tensor handoff is still text-based; the hybrid topology is ready for a real
  activation transport.

## V5

- Partition plans carry a revision. When a stage fails, the coordinator removes
  it, re-splits the remaining workers, increments the revision, and replays the
  prompt on the new topology.
- `partition` reports the revision and every recovered worker.
- Workers keep bounded KV checkpoint metadata and answer `CACHE_CHECKPOINT` /
  `RESUME_REQUEST` frames; checkpoint keys bind a prompt to a model and revision.
- KV tensor pages are not persisted yet: recovery replays the prompt, while the
  metadata protocol is ready for real cache handoff.

## V4

- Workers may advertise a pipeline stage: the model layer range they own
  (`--model-layers N --layers FIRST-LAST`) and their partitioning support.
- The coordinator validates that stage ranges cover the model contiguously and
  can print the resulting plan with `plan LAYERS [MODEL]`.
- `partition LAYERS MAX_TOKENS PROMPT` runs a prompt through the stages in layer
  order; each stage receives the previous stage's text until tensor handoff
  lands in a later version.
- Protocol version 3 carries the layer metadata while still accepting V2 and
  legacy registrations.

## V3

- Workers register their callback address and capabilities (protocol version,
  model name, context size, slots, streaming support) with the coordinator.
- Mutual TLS authenticates every coordinator and worker connection.
- The coordinator places jobs on the least-loaded compatible worker, using
  advertised slot capacity and model/context limits.
- Requests wait in a bounded queue (`--queue-limit`) instead of failing when all
  workers are busy; queue overflow is rejected with a clear error.
- A worker with `--slots N` creates N llama.cpp contexts over one loaded model,
  so up to N requests decode concurrently on that host.
- Workers load local GGUF models through a pinned llama.cpp revision.
- Streaming requests deliver UTF-8 token chunks as they are generated, with a
  final chunk carrying completion or cancellation.
- `cancel JOB_ID` stops a queued or running job; running streams receive an
  explicit cancel request and stop between tokens.
- `docker/docker-compose.yml` runs a coordinator and two workers with mounted
  certificates and model weights.

V6 is designed for a private LAN. Hybrid replicas and latency measurements are
in place, but stage handoff still forwards text rather than activations, KV
recovery replays prompts rather than restoring cache pages, and Internet-facing
hardening is still out of scope.

## Build and test

```bash
nix develop path:.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The Nix package and apps can also be built with `nix build path:.`.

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
single-response behavior and still works with V1 workers.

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

See [docs/validation.md](docs/validation.md) for the two-machine V1 test.
