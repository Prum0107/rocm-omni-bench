# AMD ROCm Troubleshooting Guide

Every entry below comes from real hardware reproduction on **1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, Ubuntu 24.04.4, ROCm 7.2.4, PyTorch 2.10.0, SGLang 0.5.23)**.

---

## 1. RDNA 3 (`gfx1100`) Wave32 & AITER Failures

**Symptoms**
- Startup fails with `ModuleNotFoundError: No module named 'sgl_kernel'` or `aiter` even for dense non-MoE models.
- Enabling AITER on RDNA 3 fails compiling Composable Kernel (`mha_batch_prefill` assumes CDNA wave64) or executes CDNA-only instructions (`v_pk_mul_f32` in `aiter.rmsnorm2d_fwd`).
- Building `sgl-kernel` for `gfx1100` without forcing wave32 causes host/device `WARP_SIZE` disagreement (64 vs 32) and `hipErrorLaunchFailure` in MoE TopK kernels.

**Fix**
1. Build `sgl-kernel` with [`environments/gfx1100/sgl-kernel-gfx1100.sh`](../environments/gfx1100/sgl-kernel-gfx1100.sh) (lifts the arch allowlist and injects `-DSGL_ROCM_WARP_SIZE=32`).
2. Install Triton-only `ROCm/aiter@c16d44b9` (`AITER_TRITON_ONLY=1 AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx1100`) so SGLang's startup imports succeed.
3. Always export the runtime guards before launching any RDNA 3 server:
   ```bash
   export SGLANG_USE_AITER=0
   export TORCH_BLAS_PREFER_HIPBLASLT=0
   ```

---

## 2. Triton Lean Attention Shared Memory (`OutOfResources`) on RDNA 3

**Symptom**
- At batch size >= 16 on `gfx1100`, Triton's `_lean_attention_decode_kernel` requests `66560 B` of LDS/shared memory, exceeding RDNA 3's `65536 B` hardware LDS limit (`OutOfResources`).

**Fix**
- Upgrade to `sgl-project/sglang-omni` `main` (includes merged PR `#5011`), which automatically defaults `gfx11`/`gfx120` GPUs to `attention_backend="triton"` with `enable_lean_attention=False`.

---

## 3. Long-Form Audio Encoder HIP OOM on 48 GB VRAM

**Symptom**
- Serving `MOSS-Transcribe-Diarize` on a 48 GB card with H100 CI flags (`--mem-fraction-static 0.8`, C=16) succeeds on `movies800times` (`800/800`), but hits `torch.OutOfMemoryError: Tried to allocate 2.55 GiB` inside the audio encoder on 40-minute meeting corpora (`aishell4-long`, `googletime`).

**Root Cause**
- `--mem-fraction-static 0.8` reserves `~44.1 GiB` for the static KV cache pool, leaving `< 4 GiB` of free VRAM for batched long-form audio encoding.

**Fix**
- For 40-minute meeting workloads on 48 GB cards, lower static KV reservation and concurrency:
  ```bash
  --mem-fraction-static 0.65 \
  --asr.engine.max-running-requests 4 \
  --asr.engine.cuda-graph-max-bs 8
  ```

---

## 4. Long Cold Startup & MIOpen Autotuning (Qwen3-TTS)

**Symptom**
- `Qwen3-TTS` server startup appears hung for several minutes with MIOpen `GemmFwdRest` workspace warnings, causing 300 s health-check scripts to time out before the HTTP server binds.

**Root Cause**
- On a cold MIOpen cache, Qwen3-TTS performs conv autotuning plus captures 100 incremental codec + 23 predictor + 51 prefill + 12 decode HIP graphs, taking `337–377 s` (`~5.5–6.3 min`) on W7900D.

**Fix**
- Set startup/readiness timeouts to at least `420 s` on cold caches.
- Persist `MIOPEN_USER_DB_PATH` (default `~/.config/miopen/`) across container restarts so subsequent launches skip autotuning.

---

## 5. PyTorch ROCm Compute Capability Collisions (`gfx1100` -> `SM110`)

**Symptom**
- On ROCm, `torch.cuda.is_available()` is `True`, `device.type == "cuda"`, and `gfx1100` reports `(major=11, minor=0)` (`SM110`).
- Unpatched `sglang_omni/utils/gpu_compat.py` leaks NVIDIA env vars (`FLASHINFER_USE_CUDA_NORM=1`, `FLASHINFER_CUDA_ARCH_LIST=11.0a`) on every ROCm launch.
- Models with hardcoded NVIDIA SM allowlists (e.g., `fishaudio/s2-pro`) fail immediately with `does not support SM110`.

**Fix**
- Track upstream PR `#4994` for `gpu_compat.py` and `sgl-omni check-gpu` ROCm support.
- In custom code, always guard NVIDIA-only paths with `torch.version.hip is None`.

---

## 6. Whisper Cross-Attention Backend & Throughput Plateau

**Symptom**
- On unpatched `sglang==0.5.23`, `openai/whisper-large-v3` crashes on ROCm because SGLang hardcodes `flashinfer` for Whisper before checking HIP; `triton` rejects encoder-decoder cross-attention and `aiter` ignores `encoder_lens`.

**Fix**
- Use upstream PR `#5020` (routes ROCm Whisper cross-attention to `torch_native` and guards CUDA-only LayerNorm / FA4 fast paths).
- Note that SGLang disables decoder graphs under `torch_native`, so W7900D throughput plateaus at `~4.4–4.6 req/s` (`WER 1.38%`), whereas decoder-only/Triton `Qwen3-ASR` reaches `66.9–104.0 req/s`.

---

## 7. Protecting ROCm PyTorch/Triton Wheels & `torchcodec` ABI

**Symptoms**
- Running bare `pip install` or `uv pip install` pulls CUDA `torch` from PyPI, breaking HIP.
- Installing `torchcodec==0.11.1` against `torch 2.10.0+rocm7.2.4` fails with `undefined symbol: torch_dtype_float4_e2m1fn_x2`.

**Fix**
- Always pass `-c /tmp/rocm_constraints.txt` pinning preinstalled `torch`, `torchaudio`, `torchvision`, and `triton` (automated in [`environments/gfx1100/setup_baremetal_rocm724.sh`](../environments/gfx1100/setup_baremetal_rocm724.sh)).
- If your evaluation script needs `torchcodec` on PyTorch `2.10.0`, pin `torchcodec==0.10.0`.
- `rocm-omni-bench` (`bench/`) avoids these ABI conflicts entirely by depending only on `httpx`.

---

## 8. Mainland China Network & Mirror Issues

If direct `huggingface.co` or PyPI downloads stall on cloud ROCm instances:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

For large checkpoints (`~4–20 GB`), `modelscope download` consistently achieved `40–55 MB/s` on AMD CN cloud instances.
