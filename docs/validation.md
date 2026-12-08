# V3 two-machine validation

Use `build-server` for the coordinator and one worker, and `test-server` for a
second worker. Both workers need a readable GGUF model, but the model paths do
not need to match.

## Before testing

1. Record both LAN addresses and the model path on each machine.
2. Generate certificates on `build-server` with
   `nix run path:.#generate-certs -- certs`.
3. Copy only `ca.crt`, `worker-two.crt`, and `worker-two.key` to
   `test-server` using a secure channel. Do not copy `ca.key`.
4. Allow TCP port 9000 on `build-server` and TCP port 9002 on `test-server`
   from the private LAN.

## Pipeline stage workers (V4)

A worker that should serve one stage of a partitioned model advertises the
layer range it owns:

```bash
shard-worker ... --model-layers 24 --layers 8-15
```

Omit both flags for the classic single-worker mode. The coordinator rejects a
stage set whose ranges do not cover the model contiguously.

## Test

1. Start the coordinator on `build-server` using port 9000.
2. Start the local worker on `build-server` using `worker-one` and port 9001.
3. Start the NixOS-managed worker on `test-server` using `worker-two` and port
   9002.
4. Run `workers` in the coordinator. Both identities must appear as `ready`.
5. Submit two long-running `infer` commands back to back. Run `jobs` and confirm
   the jobs were assigned to different workers.
6. Submit another request while both workers are busy and confirm it is rejected
   instead of queued.
7. Confirm both completed jobs contain generated text.
8. Stop one worker during a request. Confirm the job reports a transport error
   and that the worker is removed from `workers`.
9. Run `quit` with a job active and confirm the coordinator waits for it.
10. Restart the coordinator while a worker is running. Confirm the worker
    re-registers within one `--heartbeat` interval and appears as `ready`.
11. Start the coordinator with `--lease 10`, kill an idle worker, and confirm
    `workers` removes it after the lease expires.
12. Start a job against a worker whose host is unreachable and confirm it fails
    within `--connect-timeout`, then confirm `--retries` moves it to another
    ready worker.
13. Run `workers` and confirm each entry shows its model name, context size,
    slot count, and `streaming`.
14. Run `stream 64 PROMPT` and confirm tokens appear incrementally, the final
    output matches a non-streamed `infer` for the same prompt and seed, and the
    job completes successfully.
15. Start a long `stream`, run `cancel JOB_ID`, and confirm generation stops
    within a token or two, the job reports `cancelled`, and the worker returns to
    `ready`.
16. Submit `infer` to a V1 worker (if one is available) and confirm the legacy
    single-response path still works.
17. With one worker at `--slots 2`, submit four requests back to back. Confirm
    two run concurrently, `workers` shows `active 2/2`, and the rest wait as
    `queued` until a slot frees.
18. Submit more requests than `--queue-limit` and confirm the excess is rejected
    with `job queue is full` while queued jobs still complete.
19. Cancel a queued job and confirm it never reaches a worker; cancel a running
    job and confirm it reports `cancelled`.
20. Run the compose topology from `docker/README.md` and repeat steps 4, 5, and
    14 against the containerized workers.
21. Start three workers with `--model-layers 24` and layer ranges `0-7`, `8-15`,
    and `16-23`. Run `workers` and confirm each shows its `layers` range.
22. Run `plan 24 MODEL` and confirm the coordinator prints the three stages in
    layer order. Add a worker with a non-contiguous range and confirm `plan`
    rejects the set instead of silently dropping a layer.
23. Run `partition 24 16 PROMPT` and confirm the response passes through all
    three stages in order and the console prints each stage's output.
24. Start the same three stages, then stop the middle worker while a
    `partition` command is starting. Confirm the coordinator reports revision 2
    and `recovered stage-b`, and splits the layers across the two survivors.
25. Confirm `partition` still returns text after the recovery and that the
    surviving workers remain `ready`.
26. Send a `CACHE_CHECKPOINT` for a prompt, then a `RESUME_REQUEST` with the
    same key, stage, and revision. Confirm the worker acknowledges both and
    rejects a request with a stale revision.
27. Run four workers and submit `hybrid 24 2 16 one;two;three;four`. Confirm each
    prompt uses one replica per stage and the results are printed in order.
28. Confirm neighbouring prompts use different replicas, so both replicas of a
    stage appear in the worker list and complete work.
29. Submit several `infer` jobs, wait for them to finish, and run `stats`.
    Confirm the totals match and the average queue and runtime values are
    non-negative.
30. Run `ctest -R network` and confirm the connection-pool unit test reports a
    non-zero reuse count. Coordinator-side pooling is a follow-up.

Record the commands, model names, result, latency, and memory use after the
physical test. Real-model and two-host validation are required before declaring
V6 complete.
