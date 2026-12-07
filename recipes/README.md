# Native Copy-Paste Serve Recipes (No Wrapper CLI)

Every recipe uses **native upstream commands** (`sgl-omni serve ...`) directly—no wrapper CLI, no forked engine source patches.

## VRAM Tiers & Verification Status (2026-12-07)

| VRAM Tier | Target GPUs | Arch | Status | Key Flags |
| --- | --- | --- | --- | --- |
| **48 GB** | Radeon PRO W7900 / W7900D | `gfx1100` (RDNA 3) | **Verified on W7900D (ROCm 7.2.4)** | `SGLANG_USE_AITER=0`, `TORCH_BLAS_PREFER_HIPBLASLT=0`; lower `--mem-fraction-static` for 40-min audio |
| **24 GB** | Radeon RX 7900 XTX | `gfx1100` (RDNA 3) | **Pending hardware test** | Same RDNA 3 env vars + conservative `--mem-fraction-static 0.65–0.75` and lower `--max-running-requests` |
| **192 GB** | Instinct MI300X / MI308X | `gfx942` (CDNA 3) | **Pending hardware test** | Native CDNA 3 image (`lmsysorg/sglang:v0.5.23-rocm724-mi30x`); AITER enabled by default |

## Mainland China Mirrors (Optional)

When direct `huggingface.co` access is blocked or slow, export `HF_ENDPOINT` or pre-download via ModelScope before starting the server:

```bash
# Option A: Hugging Face mirror
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

# Option B: ModelScope fast download (~40–55 MB/s on AMD CN cloud)
modelscope download --model Qwen/Qwen3-ASR-0.6B --local_dir /workspace/models/Qwen3-ASR-0.6B
```

## Available Model Recipes

- [qwen3-asr.md](./qwen3-asr.md) — `Qwen3-ASR-0.6B` / `1.7B` (`upstream main` native, verified on W7900D)
- [moss-transcribe-diarize.md](./moss-transcribe-diarize.md) — `MOSS-Transcribe-Diarize` (`upstream main` native via merged PR `#5011`, verified on W7900D)
- [whisper.md](./whisper.md) — `Whisper-large-v3` / `whisper-large-v3-turbo` (`upstream PR #5020 open`, verified on W7900D)
- [qwen3-tts.md](./qwen3-tts.md) — `Qwen3-TTS` `0.6B/1.7B` Base / CustomVoice / VoiceDesign (`upstream PR #5036 open`, verified on W7900D)
