# V2 two-machine validation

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

Record the commands, model names, result, latency, and memory use after the
physical test. Real-model and two-host validation are required before declaring
V2 complete.
