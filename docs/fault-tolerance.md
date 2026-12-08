# Pipeline fault tolerance

The pipeline now treats workers with the same layer range as replicas of one
stage. The first replica is active; the rest are standbys.

## Current behavior

- Workers advertise `model_hash`, pipeline protocol/state versions, and role.
- The coordinator builds a topology and rejects mismatched model hashes or
  non-contiguous ranges.
- The coordinator checkpoints every second token by asking each stage for its
  sequence KV state with `llama_state_seq_get_data`.
- Workers pre-create pipeline contexts at startup (`--slots N` creates N warm
  contexts), so a promoted standby does not pay context-creation cost.
- On a stage I/O failure, the session promotes the next standby for that stage
  and restores the last checkpoint on every new stage with
  `llama_state_seq_set_data`.
- At most one token is replayed after a restore; its output becomes the next
  generated token. Replayed tokens are never emitted twice.
- If restore fails, the session falls back to replaying the prompt plus all
  generated tokens.
- Standby promotion is serialized across concurrent `pipeline-batch` sessions,
  so two sessions cannot restore onto the same standby at the same time.
- `SIGPIPE` is ignored so a dead stage becomes a recoverable I/O error.

## Verified scenarios

TinyLlama 1.1B Q4_K_M, 22 layers, 8 generated tokens, loopback:

| Failed stage | Active -> standby | Replay prefix | Output |
|---|---|---|---|
| stage 0 (0-7) | worker-four -> worker-one | restore at 5 tokens | ` Paris.\n\n2. B.` |
| stage 1 (8-14) | worker-four -> worker-two | restore at 4 tokens | ` Paris.\n\n2. B.` |
| stage 2 (15-21) | worker-four -> worker-three | restore at 4 tokens | ` Paris.\n\n2. B.` |

The uninterrupted run produces the same text.

Two active stages can fail at once when each has a standby. Killing stage 0 and
stage 1 together promotes both standbys and restores the same checkpoint:

```
[WARN] pipeline stage 1 failed: ...; promoting worker-two
[INFO] pipeline attempt 2 restoring checkpoint (4 tokens)
[WARN] pipeline stage 0 failed: ...; promoting worker-one
[INFO] pipeline attempt 3 restoring checkpoint (4 tokens)
 Paris.

2. B.
```

Two concurrent `pipeline-batch` sessions that share a failing stage also recover;
their promotions are serialized by the recovery lock.

## Coordinator restart

`--session-journal FILE` appends each pipeline prompt and sampled token. After a
coordinator crash, start it with the same journal, run `sessions`, then
`resume SESSION_ID`. The resume path replays the recorded prefix and continues.
A failed session remains listed until it is resumed or completes.

Tested by killing the coordinator after four tokens, restarting it, and
resuming session 1; the journal ended with `done 1 ok`.

## Standby coordinator

Run one coordinator normally and a second with `--standby`, sharing
`--ha-lock FILE` and `--session-journal FILE`. The active process holds an
exclusive `flock`; the standby blocks until the kernel releases it after the
active dies. The standby then binds the same port, waits for worker
re-registration, and automatically resumes every interrupted journal session.

Evidence:

```
[INFO] standby waiting for the active coordinator
[INFO] standby acquired the HA lock
[INFO] standby resuming session 1
[INFO] standby finished session 1:
2. B.
```

The original console client is not preserved; the resumed output is emitted by
the standby. A networked client protocol would be needed to stream takeover
output back to the original caller.

## Roadmap status

- [x] Warm standby contexts
- [x] Simultaneous failures with multiple standbys
- [x] Concurrent `pipeline-batch` recovery serialization
- [x] Coordinator restart recovery via journal/resume
- [x] Standby coordinator takeover with automatic journal resume
- [ ] Physical multi-host failure test (procedure: `docs/multi-host-validation.md`)

## Limits

- State is transferred to the coordinator every second token. For an 8-layer
  stage with a 6-token prompt the state is about 133 KiB; longer contexts grow.
- KV state is chunked at 256 KiB per frame.
- Warm contexts are pre-created, but a standby's context is only reused after a
  session finishes; concurrent sessions create extra contexts.
- Recovery is serialized, but a promoted standby can still serve multiple
  sessions concurrently.
- The journal supports restart/resume, not live multi-coordinator HA.
- Physical multi-host failure testing still requires a second machine.

## Reproduce

```bash
# one stage failure
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/failover.sh 1 models/model.gguf

# two simultaneous stage failures
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/multi_failover.sh models/model.gguf

# coordinator crash and resume
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/journal_resume.sh models/model.gguf

# standby takeover with automatic resume
WORKER="$PWD/build-pipeline/shard-worker" \
COORDINATOR="$PWD/build/shard-coordinator" \
prototype/ha_failover.sh models/model.gguf
```
