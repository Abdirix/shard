# Layer pipelining prototype

`pipeline_spike.cpp` is the M1 proof that a Llama model can be split into two
contexts and produce the same logits as the full model.

## Build

Prepare a writable, patched llama.cpp tree:

```bash
export LLAMA_CPP_SOURCE=/path/to/llama.cpp   # pinned revision
scripts/prepare-llama-pipeline.sh
```

Build llama.cpp:

```bash
cd .cache/llama.cpp
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_OPENSSL=OFF
cmake --build build -j"$(nproc)" --target llama
```

Build and run the spike:

```bash
LLAMA="$PWD/.cache/llama.cpp"
mkdir -p build-prototype
g++ -std=c++17 -O2 prototype/pipeline_spike.cpp \
  -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
  "$LLAMA/build/bin/libllama.so" \
  -Wl,-rpath,"$LLAMA/build/bin" \
  -o build-prototype/pipeline_spike

./build-prototype/pipeline_spike models/model.gguf 11 4
```

The split layer defaults to half the model. The spike compares the next-token
logits and a few greedy steps against a full-model context.

## End-to-end pipeline

After building the worker against the patched tree:

```bash
COORDINATOR="$PWD/build/shard-coordinator" \
WORKER="$PWD/build-pipeline/shard-worker" \
prototype/pipeline_e2e.sh models/model.gguf
```

This starts two stages (`0-10` and `11-21` for a 22-layer model), runs one
`pipeline` request, then a two-request `pipeline-batch`.

## Memory sharding

```bash
WORKER="$PWD/build-pipeline/shard-worker" prototype/measure_rss.sh models/model.gguf
```

Compares the resident set of a full-model worker with the two split stages.
See `docs/pipeline-validation.md` for the recorded results.

## Replay failover

```bash
COORDINATOR="$PWD/build/shard-coordinator" \
WORKER="$PWD/build-pipeline/shard-worker" \
prototype/failover.sh 1 models/model.gguf
```

Starts three stages plus a standby for the selected stage, kills the active
standby's peer mid-generation, and checks that replay produces the same text.
The argument is `0`, `1`, or `2`.

## Multiple failures and coordinator resume

```bash
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/multi_failover.sh models/model.gguf

WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/journal_resume.sh models/model.gguf
```

`multi_failover.sh` kills two active stages with standbys. `journal_resume.sh`
kills the coordinator mid-generation, restarts it, and resumes the journaled
session. `ha_failover.sh` runs a standby coordinator, kills the active one, and
verifies the standby takes over the lock and auto-resumes the session.
