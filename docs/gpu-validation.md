# GPU validation (manual)

Shard ships CPU-only by default. The optional CUDA worker build exists so a
worker can offload model layers to an NVIDIA GPU, but GPU execution is not part
of the automated test suite. All automated tests and the current benchmark
workflow run on CPU.

Run this checklist once on a GPU host before trusting or publishing GPU numbers.
The reference target is a Hetzner GEX45 (RTX PRO 4000 Blackwell SFF, 24 GB), but
the same steps apply to larger cards.

## Prerequisites

- NVIDIA driver with a GPU visible in `nvidia-smi`.
- CUDA 12.8 or newer for Blackwell (`sm_120`).
- Docker with the NVIDIA Container Toolkit, if using the CUDA image.
- A GGUF model that fits the available VRAM, plus a few GB for KV cache.
- Certificates and a coordinator in the same private network as the worker.

## Checklist

1. **GPU is visible.**

   ```bash
   nvidia-smi
   ```

2. **Build or pull the CUDA worker.**

   ```bash
   docker build -f docker/Dockerfile.worker.cuda -t shard-worker-cuda .
   ```

3. **Single request smoke test.** Run `--once` with full offload and confirm
   coherent output:

   ```bash
   docker run --gpus all --rm --network host \
     -v /srv/models:/models:ro \
     shard-worker-cuda \
     --model /models/model.gguf \
     --coordinator 127.0.0.1:9000 \
     --listen 0.0.0.0:9001 \
     --gpu-layers all --slots 1 --once \
     --cert /certs/worker-one.crt \
     --key /certs/worker-one.key \
     --ca /certs/ca.crt
   ```

   (`--once` still requires a reachable coordinator registration endpoint.)

4. **Confirm offload actually happened.** While the worker is running, check
   that the process appears in `nvidia-smi` and that VRAM usage is roughly the
   model size plus context:

   ```bash
   nvidia-smi --query-compute-apps=pid,used_memory --format=csv
   ```

   Also look for `gpu layers all` in the worker startup log.

5. **CPU fallback still works.** Start the same image with
   `--gpu-layers 0` and confirm it generates without using the GPU.

6. **Compare outputs.** Run the same prompt with `--gpu-layers 0` and
   `--gpu-layers all`. Outputs need not be bit-identical (GPU and CPU floating
   point differ), but both must be coherent and complete.

7. **Measure the ceiling.** Build or run `llama-bench` from the same pinned
   llama.cpp revision with `-ngl 99` and the same GGUF and thread count. Record
   prompt-processing and token-generation throughput.

8. **Find the VRAM limit.** Repeat with `--slots 1`, `2`, and `4` and a
   representative context size. Record VRAM usage and the point where context
   creation fails. Confirm an out-of-memory condition produces a clear error,
   not a crash.

9. **Run through Shard.** Start the coordinator and one GPU worker over the
   private network. Verify `workers` shows the worker as ready, then check
   `infer`, `stream`, `cancel`, and `stats`. Repeat with a second worker if
   available.

10. **Only then scale.** Use multiple GPU workers for a GPU scaling run. Do not
    mix CPU and GPU workers when measuring scaling: placement is by free slots,
    not by speed, so GPU workers finish early and idle.

## What to record

- GPU model, VRAM, driver version, CUDA version.
- llama.cpp revision and Shard commit.
- GGUF file, quantization, context size, `--slots`, `--threads`.
- Whether `--gpu-layers` was `0`, a layer count, or `all`.
- Prompt-processing and token-generation throughput, TTFT, end-to-end latency,
  and peak VRAM for each configuration.
- Any throttling reported by `nvidia-smi dmon`.

Until this checklist has been run, there are no GPU results for Shard.
