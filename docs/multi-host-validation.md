# Physical multi-host validation

This is the only roadmap item that cannot be run on a single machine. Use at
least two hosts on the same private network.

## Prerequisites

- Host A: coordinator plus stage 0.
- Host B: stage 1, and optionally a standby for stage 0 or stage 1.
- The same GGUF model and `model_hash` on every stage host.
- Certificates: coordinator cert/key on host A; one worker cert/key per worker.
- Ports: coordinator `9000`; worker callback ports `9001`, `9002`, ... open only
  to the coordinator's private address.
- The patched worker build on every host (CMake applies
  `patches/llama-pipeline.patch` automatically).

## Topology

Example two-stage run with a standby for stage 1:

| Host | Role | Layers | Port |
|---|---|---|---|
| A | coordinator | - | 9000 |
| A | worker-one | 0-10 | 9001 |
| B | worker-two (active) | 11-21 | 9002 |
| B | worker-three (standby) | 11-21 | 9003 |

## Start

Host A:

```bash
./build/shard-coordinator --listen 0.0.0.0:9000 \
  --cert certs/shard-coordinator.crt \
  --key certs/shard-coordinator.key --ca certs/ca.crt \
  --session-journal /var/lib/shard/journal.log \
  --ha-lock /var/lib/shard/ha.lock

./build-pipeline/shard-worker --model model.gguf \
  --model-layers 22 --layers 0-10 \
  --listen 0.0.0.0:9001 --coordinator <host-a-ip>:9000 \
  --cert certs/worker-one.crt --key certs/worker-one.key --ca certs/ca.crt
```

Host B:

```bash
./build-pipeline/shard-worker --model model.gguf \
  --model-layers 22 --layers 11-21 \
  --listen 0.0.0.0:9002 --coordinator <host-a-ip>:9000 \
  --cert certs/worker-two.crt --key certs/worker-two.key --ca certs/ca.crt

./build-pipeline/shard-worker --model model.gguf \
  --model-layers 22 --layers 11-21 \
  --listen 0.0.0.0:9003 --coordinator <host-a-ip>:9000 \
  --cert certs/worker-three.crt --key certs/worker-three.key --ca certs/ca.crt
```

## Checks

1. On host A, run `topology 22`. Confirm one active and one standby for stage 1
   and that both hosts appear.
2. Run `pipeline 22 8 The capital of France is`. Record the output and latency.
3. On host B, kill the active stage 1 worker (`kill -9`).
4. Run `pipeline` again. Confirm:
   - the coordinator reports `promoting` the standby;
   - the output matches the uninterrupted run;
   - recovery latency and restored token count are logged.
5. Start a standby coordinator on host B with the same journal and HA lock:
   ```bash
   ./build/shard-coordinator --listen 0.0.0.0:9000 ... \
     --session-journal /var/lib/shard/journal.log \
     --ha-lock /var/lib/shard/ha.lock --standby
   ```
   Note: the HA lock file must be on shared storage, or both coordinators must
   run on the same host; `flock` does not work across independent local
   filesystems.
6. Kill the active coordinator mid-generation. Confirm the standby takes over,
   waits for worker heartbeats, and resumes the journaled session.

## Record

- Host CPU/GPU models, RAM, link speed, and IPs.
- Model file hash, `--threads`, `--slots`.
- Uninterrupted output/latency.
- Failure output/latency, promoted replica, replayed tokens, checkpoint bytes.
- Recovery time for stage and coordinator failures.

Until this runs, physical multi-host behavior is unverified.
