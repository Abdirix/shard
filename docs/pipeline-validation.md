# Real layer pipeline validation

These are the observed results for the layer-pipelining prototype. The model is
TinyLlama 1.1B Chat Q4_K_M (22 layers, 2048 embeddings) running on CPU over
loopback. Multi-host testing was not available in this environment; three-stage
runs used three worker processes on one host.

## M0: llama.cpp RPC baseline

Two local `rpc-server` processes, `llama-completion --rpc ... -ngl 99 -sm layer`:

```
load time = 833.84 ms
prompt eval = 467.63 ms / 18 tokens (25.98 ms/token, 38.49 tok/s)
eval        = 323.96 ms / 7 runs   (46.28 ms/token, 21.61 tok/s)
```

This confirms real remote layer distribution exists as an alternative baseline.
It is not an apples-to-apples comparison with Shard because sampling, token
limits, and transport differ.

## M1: two-context split matches the full model

`prototype/pipeline_spike.cpp`, split at layer 11:

```
model layers=22 embd=2048 split=11 threads=4
next token full=3681 split=3681 match=yes max_abs_diff=0.000000
step 1 full=29889 split=29889 match=yes diff=0.000000
step 2 full=13 split=13 match=yes diff=0.000000
step 3 full=13 split=13 match=yes diff=0.000000
step 4 full=29906 split=29906 match=yes diff=0.000000
pipeline matches full model
```

## M2/M3: two-stage and three-stage text matches one full stage

Prompt: `The capital of France is`, 8 tokens. All three topologies produced the
same text: ` Paris.\n\n2. B.`

- Two stages: layers `0-10` and `11-21`.
- Three stages: layers `0-7`, `8-14`, and `15-21`.
- One stage: layers `0-21` (full model through the pipeline path).

## M4: layer weights and KV cache are sharded

Resident set after a pipeline request, same host:

| Worker | Layers | RSS |
|---|---:|---:|
| Full model | 0-21 | 674,904 KB |
| First stage | 0-10 | 308,212 KB |
| Second stage | 11-21 | 353,984 KB |

The partial load skips unrelated layer tensors (`done_getting_tensors: partial
load — used 102 of 201 tensors`). Global tensors such as the token embedding and
output projection are still loaded on every stage, so the split is not perfectly
proportional.

## M5: concurrent pipeline requests overlap

`pipeline-batch 2 22 8 ...` on a two-stage pipeline:

```
pipeline batch 1 (2525.22 ms): Paris...
pipeline batch 2 (2494.86 ms): Berlin...
pipeline batch 2 requests in 2525.37 ms (0.791962 req/s)
```

A single request took about the same wall time (~2.5 s), so two requests
completed in roughly the time of one. This is request-level pipeline overlap.
Token-level overlap for a single request is not possible because token `t+1`
cannot enter the first stage until the last stage samples token `t`.

## Fault tolerance: replay failover

Two workers with the same layer range form an active/standby stage. The
coordinator checkpoints KV state every second token. Killing the active replica
promotes the standby, restores the checkpoint, replays at most one token, and
continues:

```
[WARN] pipeline stage 1 failed: TLS read failed: ...; promoting worker-two
[INFO] pipeline attempt 2 restoring checkpoint (4 tokens)
 Paris.

2. B.
```

The same restore works when stage 0 or stage 2 is killed. All three cases
produce the uninterrupted output ` Paris.\n\n2. B.` See
`docs/fault-tolerance.md` for the recovery model and limits.

## Primary path: infer and stream

`infer` and `stream` now run through the pipeline job manager. One pipeline is
active at a time; additional jobs queue. `jobs`, `stats`, and `cancel` work on
pipeline jobs.

Verified on the two-stage loopback topology:

```
Execution mode: pipeline (one active)
Started job 1
1  succeeded   Paris.
jobs 1  queued 0  running 0  succeeded 1  failed 0  cancelled 0 ...
Started job 2
 Berlin.
2. The capital
2  succeeded   Berlin.
```

Cancelling a running 32-token job produced `1  cancelled  cancelled` and
`cancelled 1` in `stats`. With no stage workers registered, `infer` reports:

```
[ERROR] no pipeline topology: start stage workers with --model-layers/--layers
or pass --pipeline-layers
```

Legacy `partition`, `hybrid`, and `plan` are hidden from default help; `help
legacy` lists them. `--pipeline-only` rejects those legacy commands.

## Limitations

- Only Llama-family models are supported by the llama.cpp patch.
- Activation transport is float32, chunked to fit the 1 MiB frame limit.
- The coordinator relays activations; there is no direct worker-to-worker link.
- Weight sharding still loads global tensors on every stage.
- GPU support is unchanged and untested for the pipeline path.
- Multi-host networking was not measured here; loopback only.
