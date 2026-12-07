# Recipe: MOSS-Transcribe-Diarize

- **Upstream Status (2026-12-07)**: Supported natively on `sgl-project/sglang-omni` `main` (PR `#5011` merged).
- **Verified Hardware**: 1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, ROCm 7.2.4, SGLang 0.5.23).
- **Observed W7900D Performance (`movies800times`, 800/800, 0 fail)**:
  - C=16 non-stream: CER `5.80%`, cpCER `12.97%`, `8.01 req/s`, RTFx `92.63`.
  - C=16 stream: CER `5.83%`, cpCER `12.97%`, `10.74 req/s`, RTFx `124.32`, TTFT `64.5 ms`.
  - C=64 non-stream: CER `5.80%`, cpCER `13.08%`, `24.16 req/s`, RTFx `279.52`, peak VRAM `40.34 GiB`.

## 48 GB (`gfx1100` — W7900 / W7900D, Verified)

### Standard Short/Medium Clips (up to C=64)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --asr.engine.max-running-requests 64 \
  --asr.engine.cuda-graph-max-bs 64 \
  --mem-fraction-static 0.8 \
  --port 8000
```

### Long-Form 40-Minute Meeting Audio on 48 GB VRAM

> **Verified VRAM Boundary**: With `--mem-fraction-static 0.8` on a 48 GB card, SGLang's static KV pool reserves `~44.1 GiB`, leaving `< 4 GiB` for batched audio encoding—causing `torch.OutOfMemoryError` on 16 concurrent ~40-minute recordings (`aishell4-long` / `googletime`). Lower `--mem-fraction-static` and concurrency for long meetings:

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --asr.engine.max-running-requests 4 \
  --asr.engine.cuda-graph-max-bs 8 \
  --mem-fraction-static 0.65 \
  --port 8000
```

## 24 GB (`gfx1100` — RX 7900 XTX, Pending Hardware Test)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --asr.engine.max-running-requests 8 \
  --asr.engine.cuda-graph-max-bs 8 \
  --mem-fraction-static 0.65 \
  --port 8000
```

## 192 GB (`gfx942` — MI300X / MI308X, Pending Hardware Test)

```bash
sgl-omni serve \
  --model-path OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --asr.engine.max-running-requests 64 \
  --asr.engine.cuda-graph-max-bs 64 \
  --mem-fraction-static 0.8 \
  --port 8000
```

## Benchmark Command (`rocm-omni-bench`)

```bash
rocm-omni-bench diarize \
  --base-url http://127.0.0.1:8000 \
  --model OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --manifest data/movies800.jsonl \
  --lang zh --concurrency 16 --stream \
  --engine sglang-omni --engine-version 0.2.0 \
  --output results/moss_td_c16_stream.json
```
