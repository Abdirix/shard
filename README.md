# Shard

Shard is a C++20 distributed inference runtime built around llama.cpp. The goal
is to let a coordinator send inference work to independent workers through a
small, explicit protocol that can later scale beyond one machine.

V0 proves that boundary locally: a coordinator sends a prompt over TCP, a
worker runs a GGUF model, and the generated text is returned as one response.

## What the MVP does

- Loads a GGUF model once through a pinned llama.cpp revision
- Runs the coordinator and worker as separate processes
- Binds the worker to `127.0.0.1` and handles one request at a time
- Handles partial I/O, timeouts, disconnects, and malformed messages
- Limits messages to 1 MiB and generation to 256 tokens
- Tests the protocol and coordinator-to-mock-worker TCP path

## Build and test

```bash
nix develop path:.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For a protocol-only build, add `-DSHARD_BUILD_WORKER=OFF` to the CMake command.
The flake provides the pinned llama.cpp source; the build never downloads model
weights.

## Run

Start a worker with a local GGUF model:

```bash
./build/shard-worker --model /path/to/model.gguf --port 9000
```

Send it a prompt:

```bash
./build/shard-coordinator \
  --worker 127.0.0.1:9000 \
  --prompt "What is Linux?" \
  --max-tokens 64
```

Messages use a 1-byte type and 4-byte network-order payload length. Inference
requests contain a token limit followed by a UTF-8 prompt; responses contain
UTF-8 text or an explicit error.

## Project status

The worker compiles and links against the pinned llama.cpp API, and the release
and sanitizer test suites pass. No GGUF model was available in the release
environment, so real token generation, latency, and memory use are not yet
measured.

Next steps are a real-model benchmark, worker registration, scheduling, and a
secure transport before allowing remote connections.
