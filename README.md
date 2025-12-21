# Shard

Shard is a small distributed inference runtime for sending GGUF model requests
to workers on other machines. It keeps the protocol and scheduling logic
explicit so the system can grow into a dedicated inference scheduler.

## V1

- Workers register their callback address with the coordinator.
- Mutual TLS authenticates every coordinator and worker connection.
- The coordinator schedules jobs across available workers in round-robin order.
- One job runs per worker; requests are rejected immediately when all are busy.
- Workers load local GGUF models through a pinned llama.cpp revision.

V1 is designed for a private LAN. It does not yet provide heartbeats, automatic
re-registration, request queues, token streaming, or Internet-facing hardening.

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

The coordinator accepts `workers`, `infer MAX_TOKENS PROMPT`, `jobs`, `help`,
and `quit`. Open the coordinator registration port and each worker callback
port only on the private network.

See [docs/validation.md](docs/validation.md) for the two-machine V1 test.
