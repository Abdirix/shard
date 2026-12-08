# Pipeline fault tolerance

The pipeline now treats workers with the same layer range as replicas of one
stage. The first replica is active; the rest are standbys.

## Current behavior

- Workers advertise `model_hash`, pipeline protocol/state versions, and role.
- The coordinator builds a topology and rejects mismatched model hashes or
  non-contiguous ranges.
- The coordinator checkpoints every second token by asking each stage for its
  sequence KV state with `llama_state_seq_get_data`.
- On a stage I/O failure, the session promotes the next standby for that stage
  and restores the last checkpoint on every new stage with
  `llama_state_seq_set_data`.
- At most one token is replayed after a restore; its output becomes the next
  generated token. Replayed tokens are never emitted twice.
- If restore fails, the session falls back to replaying the prompt plus all
  generated tokens.
- `SIGPIPE` is ignored so a dead stage becomes a recoverable I/O error.

## Verified scenarios

TinyLlama 1.1B Q4_K_M, 22 layers, 8 generated tokens, loopback:

| Failed stage | Active -> standby | Replay prefix | Output |
|---|---|---|---|
| stage 0 (0-7) | worker-four -> worker-one | restore at 5 tokens | ` Paris.\n\n2. B.` |
| stage 1 (8-14) | worker-four -> worker-two | restore at 4 tokens | ` Paris.\n\n2. B.` |
| stage 2 (15-21) | worker-four -> worker-three | restore at 4 tokens | ` Paris.\n\n2. B.` |

The uninterrupted run produces the same text.

## Limits

- Single coordinator; coordinator failure is not recovered yet.
- State is transferred to the coordinator every second token. For an 8-layer
  stage with a 6-token prompt the state is about 133 KiB; longer contexts grow.
- KV state is chunked at 256 KiB per frame.
- A standby has the model and layer range loaded, but creates its context on
  restore. A pre-created warm context is future work.
- Concurrent sessions may contend for the same standby.
- Coordinator failure is not recovered.

## Reproduce

```bash
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/failover.sh 1 models/model.gguf
```

The argument is the stage to kill: `0`, `1`, or `2`.
