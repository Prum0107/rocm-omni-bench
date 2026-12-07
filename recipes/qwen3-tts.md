# Recipe: Qwen3-TTS (`0.6B-Base` / `1.7B-Base` / `1.7B-CustomVoice` / `1.7B-VoiceDesign`)

- **Upstream Status (2026-12-07)**: **`upstream PR open`** (`sgl-project/sglang-omni` PR `#5036`). Without `#5036`, ROCm hits three blockers:
  1. `utils/snake_beta.py` passes NVIDIA-only `enable_reflect_ftz` and `libdevice.div_rn` to AMD Triton.
  2. `CudaDeviceGraphBackend` captures inside `inference_mode` and poisons subsequent `no_grad` Talker/predictor HIP graph captures.
  3. RDNA 3 requires Triton attention with lean attention disabled.
- **Verified Hardware**: 1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, ROCm 7.2.4, SGLang 0.5.23).
- **Extra Python Dependency**: `qwen-tts` (installed by `setup_baremetal_rocm724.sh` when `INSTALL_AUDIO_EXTRAS=1`).
- **Cold Startup Note**: First startup on a fresh MIOpen cache takes `~5.5–6.3 min` (`337–377 s`) on W7900D due to MIOpen conv autotuning + 100 incremental codec + 23 predictor + 51 prefill + 12 decode HIP graphs. Allow at least `420 s` startup timeout.

## 48 GB (`gfx1100` — W7900 / W7900D, Verified with PR `#5036`)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --port 8000
```

Other verified checkpoints (`--model-path`):
- `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (peak VRAM `40.62 GiB`, stream TTFA `276–282 ms`, stream RTF `0.584–0.588`)
- `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (peak VRAM `40.89 GiB`, stream TTFA `269–274 ms`, stream RTF `0.651–0.656`)
- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (peak VRAM `41.97 GiB`, stream TTFA `193–198 ms`, stream RTF `0.639–0.649`)

## 24 GB (`gfx1100` — RX 7900 XTX, Pending Hardware Test)

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0

sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --mem-fraction-static 0.65 \
  --port 8000
```

## 192 GB (`gfx942` — MI300X / MI308X, Pending Hardware Test)

```bash
sgl-omni serve \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --port 8000
```

## Benchmark Command (`rocm-omni-bench`)

```bash
# Streaming PCM benchmark (measures TTFA, RTF, PCM alignment & duration):
rocm-omni-bench tts \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --manifest data/tts_prompts.jsonl \
  --stream --sample-rate 24000 \
  --engine sglang-omni --engine-version "pr-5036" \
  --output results/qwen3_tts_customvoice_stream.json
```
