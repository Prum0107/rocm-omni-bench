# Recipe: Qwen3-ASR (`0.6B` / `1.7B`)

- **Upstream Status (2026-12-07)**: Supported natively on `sgl-project/sglang-omni` `main`.
- **Verified Hardware**: 1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, ROCm 7.2.4, SGLang 0.5.23).
- **Observed W7900D Startup & VRAM**:
  - `Qwen3-ASR-0.6B`: startup `66–72 s`, peak VRAM `43.43 GiB` (default `--mem-fraction-static`).
  - `Qwen3-ASR-1.7B`: startup `86 s`, peak VRAM `43.52 GiB`.

## 48 GB (`gfx1100` — W7900 / W7900D, Verified)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0
# Optional (Mainland China):
# export HF_ENDPOINT=https://hf-mirror.com

sgl-omni serve \
  --model-path Qwen/Qwen3-ASR-0.6B \
  --port 8000
```

For `1.7B`, replace `--model-path` with `Qwen/Qwen3-ASR-1.7B`.

## 24 GB (`gfx1100` — RX 7900 XTX, Pending Hardware Test)

Reserve slightly less static KV pool to leave headroom for encoder activations and HIP graph capture:

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path Qwen/Qwen3-ASR-0.6B \
  --mem-fraction-static 0.72 \
  --port 8000
```

## 192 GB (`gfx942` — MI300X / MI308X, Pending Hardware Test)

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-ASR-1.7B \
  --port 8000
```

## Benchmark Command (`rocm-omni-bench`)

```bash
rocm-omni-bench asr \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-ASR-0.6B \
  --manifest data/seedtts_en.jsonl \
  --lang en --concurrency 32 --warmup 2 \
  --engine sglang-omni --engine-version 0.2.0 \
  --output results/qwen3_asr_0.6b_en.json
```
