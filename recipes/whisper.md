# Recipe: Whisper (`whisper-large-v3` / `whisper-large-v3-turbo`)

- **Upstream Status (2026-12-07)**: **`upstream PR open`** (`sgl-project/sglang-omni` PR `#5020`). Without `#5020`, SGLang 0.5.23 routes Whisper cross-attention to CUDA-only `flashinfer`. PR `#5020` selects `torch_native` cross-attention on ROCm and guards CUDA-only LayerNorm / FA4 fast paths.
- **Verified Hardware**: 1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, ROCm 7.2.4, SGLang 0.5.23).
- **Observed W7900D Startup & Performance**:
  - `openai/whisper-large-v3`: startup `42.0 s`, peak VRAM `43.34 GiB`, SeedTTS EN (`1088/1088`) WER `1.38%` @ `4.57 req/s` (`RTFx 21.63`), SeedTTS ZH (`2020/2020`) CER `6.64%` @ `3.50 req/s` (`RTFx 16.37`).
  - Note: decoder HIP graphs are automatically disabled under `torch_native` cross-attention, so throughput plateaus around `~4.4–4.6 req/s` while encoder HIP graphs (`8/4/2/1`) remain active.

## 48 GB (`gfx1100` — W7900 / W7900D, Verified with PR `#5020`)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

For the faster distilled checkpoint, substitute `openai/whisper-large-v3-turbo`.

## 24 GB (`gfx1100` — RX 7900 XTX, Pending Hardware Test)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --mem-fraction-static 0.72 \
  --port 8000
```

## 192 GB (`gfx942` — MI300X / MI308X, Pending Hardware Test)

```bash
sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

## Benchmark Command (`rocm-omni-bench`)

```bash
rocm-omni-bench asr \
  --base-url http://127.0.0.1:8000 \
  --model openai/whisper-large-v3 \
  --manifest data/seedtts_en.jsonl \
  --lang en --concurrency 32 --warmup 2 \
  --engine sglang-omni --engine-version "pr-5020" \
  --output results/whisper_large_v3_en.json
```
