# Shard

Shard is a C++20 remote LLM inference runtime. Its V0 MVP runs a coordinator
and a llama.cpp-backed worker as separate local processes: the coordinator
sends a prompt over TCP, the worker generates text with a local GGUF model,
and the complete response comes back over the same connection.

## MVP capabilities

- Real CPU inference through a pinned llama.cpp revision
- A worker bound only to `127.0.0.1`, processing one request at a time
- Explicit binary framing with network-byte-order integers
- Correct partial read/write, disconnect, timeout, and malformed-message handling
- A 1 MiB message limit, a 256-token generation cap, and context-capacity checks
- Model-independent protocol and localhost integration tests

V0 deliberately excludes streaming, authentication, multiple workers, GPUs,
HTTP, model partitioning, and automatic model downloads.

## Validation status

The worker compiles and links against the exact llama.cpp revision pinned by
the flake. Release and sanitizer test suites cover framing, validation,
timeouts, disconnects, and coordinator-to-mock-worker TCP communication. This
release environment did not contain a GGUF model, so model-dependent token
generation, latency, and memory use have not yet been measured. Model weights
are intentionally never downloaded by the build or stored in this repository.

## Protocol

Every message starts with a one-byte type and a four-byte payload length. An
`INFER_REQUEST` (`0x01`) payload is a four-byte maximum token count followed by
the UTF-8 prompt. `INFER_RESPONSE` (`0x02`) and `ERROR` (`0xFF`) contain UTF-8
text. All multi-byte integers use network byte order.

## Build and test

The flake pins llama.cpp and exports its immutable source path as
`LLAMA_CPP_SOURCE`; CMake never downloads a second copy.

```bash
nix develop path:.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For protocol-only development without llama.cpp:

```bash
cmake -S . -B build -DSHARD_BUILD_WORKER=OFF
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run

Model files are supplied by the operator and must remain outside this
repository. A small quantized GGUF model is appropriate for initial CPU tests.

Terminal 1:

```bash
./build/shard-worker \
  --model /absolute/path/to/model.gguf \
  --port 9000 \
  --context 2048 \
  --timeout 300
```

Terminal 2:

```bash
./build/shard-coordinator \
  --worker 127.0.0.1:9000 \
  --prompt "What is Linux?" \
  --max-tokens 64 \
  --timeout 300
```

The worker loads the model exactly once at startup. Each accepted connection
carries one request and one response. Inference is deliberately serialized.

## Repository layout

```text
common/       Framing, validation, socket I/O, and localhost client
coordinator/  User-facing request CLI
worker/       Sequential TCP server and llama.cpp inference engine
tests/        Protocol unit tests and mock-worker TCP integration tests
```

## Roadmap

The next useful step is V1 worker registration and scheduling. Authentication,
remote binding, and transport security must be designed before exposing Shard
beyond localhost.

## License

MIT. llama.cpp remains under its own upstream license.
