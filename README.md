# Shard

Shard is a small distributed inference runtime for sending GGUF model requests
to workers on other machines. It keeps the protocol and scheduling logic
explicit so the system can grow into a dedicated inference scheduler.

## V2

- Workers register their callback address and capabilities (protocol version,
  model name, context size, slots, streaming support) with the coordinator.
- Mutual TLS authenticates every coordinator and worker connection.
- The coordinator schedules jobs across available workers in round-robin order.
- One job runs per worker; requests are rejected immediately when all are busy.
- Workers load local GGUF models through a pinned llama.cpp revision.
- Streaming requests deliver UTF-8 token chunks as they are generated, with a
  final chunk carrying completion or cancellation.
- `cancel JOB_ID` stops a running stream: the coordinator closes the stream and
  sends an explicit cancel request to the worker, which stops between tokens.

V2 is designed for a private LAN. It does not yet provide request queues,
resource-aware placement, model partitioning, or Internet-facing hardening.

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

See [docs/validation.md](docs/validation.md) for the two-machine V1 test.
