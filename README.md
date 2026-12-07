# rocm-omni-bench

**Neutral, reproducible AMD ROCm multimodal audio benchmarks, engine-agnostic OpenAI-compatible evaluation CLI, and copy-paste RDNA 3 / CDNA 3 setup recipes.**

## What This Project Does (and Does Not Do)

- **Reproducible ROCm Environments (`environments/`)**: Bare-metal / cloud-container setup scripts and Docker recipes for workstation/consumer **RDNA 3 (`gfx1100`: Radeon PRO W7900/W7900D 48 GB, RX 7900 XTX 24 GB)** and **CDNA 3 (`gfx942`: MI300X/MI308X 192 GB)**.
- **Engine-Agnostic Benchmark CLI (`bench/`)**: Benchmarks any OpenAI-compatible `/v1/audio/transcriptions` and `/v1/audio/speech` server (ASR, Diarization, TTS) with **only `httpx` as a runtime dependency** (pure-Python WER/CER, Hungarian `cpCER`, TTFT/TTFA, RTF/RTFx, WAV/PCM integrity checks, standardized JSON + leaderboard Markdown output). Targets `SGLang-Omni` in `v0.1` and works unchanged with `vLLM-Omni` or native PyTorch servers.
- **Native Copy-Paste Recipes & Pitfall Docs (`recipes/`, `docs/`)**: Direct upstream commands grouped by 24 GB / 48 GB / 192 GB VRAM—zero wrapper CLI, zero forked engine source patches (all engine fixes go upstream via PRs).

---

## Hardware & Engine Verification Matrix (as of 2026-12-07)

| Target | Arch / VRAM | Engine | Status | Notes |
| --- | --- | --- | --- | --- |
| **Radeon PRO W7900D** | `gfx1100` / 48 GB | `SGLang-Omni` (`v0.5.23`) | **Verified** | ROCm 7.2.4, PyTorch `2.10.0+rocm7.2.4`, Python 3.12.3 |
| **Radeon RX 7900 XTX** | `gfx1100` / 24 GB | `SGLang-Omni` | **Pending hardware test** | Shares `gfx1100` ISA; 24 GB flags provided in `recipes/` |
| **Instinct MI300X / MI308X** | `gfx942` / 192 GB | `SGLang-Omni` | **Pending hardware test** | Upstream `mi30x` Docker base referenced in `environments/` |
| **vLLM-Omni** | `gfx1100` / `gfx942` | `vLLM-Omni` | **Planned** | Compatible with `rocm-omni-bench` via OpenAI Audio API |
| **Custom Dockerfiles** | `gfx1100` | `SGLang-Omni` | **Untested** | Pending first Linux/AMD host `docker build` verification |

---

## Verified Benchmark Results — 1x AMD Radeon PRO W7900D (`gfx1100`, 48 GB, ROCm 7.2.4)

All numbers below were measured on `2026-12-06` on 1x Radeon PRO W7900D (`47.98 GiB` VRAM, Ubuntu 24.04.4, AMDGPU `7.1.3`, ROCm `7.2.4`, PyTorch `2.10.0+rocm7.2.4`, Triton `3.6.0+rocm7.2.4`, SGLang `0.5.23`, `SGLANG_USE_AITER=0`, `TORCH_BLAS_PREFER_HIPBLASLT=0`).

### ASR & Diarization

| Model | Upstream Status (2026-12-07) | Workload | Concurrency / Mode | Coverage | Accuracy | Throughput (req/s) | RTFx | TTFT (mean) | Latency mean / P50 / P95 |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `Qwen/Qwen3-ASR-0.6B` | `main` native | `seedtts-en` | C=32 non-stream | `1088/1088` (0 fail) | **WER 1.61%** | **104.03** | **492.68** | n/a | `0.303 / 0.301 / 0.392 s` |
| `Qwen/Qwen3-ASR-0.6B` | `main` native | `seedtts-zh` | C=32 non-stream | `2020/2020` (0 fail) | **CER 1.01%** | **113.89** | **533.20** | n/a | `0.279 / 0.279 / 0.366 s` |
| `Qwen/Qwen3-ASR-0.6B` | `main` native | `seedtts-en` | C=64 stream | `200/200` (0 fail) | **WER 1.21–1.45%** | **146.55** | **684.5** | `96.9 ms` | `0.378 / - / 0.554 s` |
| `Qwen/Qwen3-ASR-1.7B` | `main` native | `seedtts-en` | C=32 non-stream | `1088/1088` (0 fail) | **WER 1.23%** | **66.85** | **316.62** | n/a | `0.473 / 0.470 / 0.601 s` |
| `Qwen/Qwen3-ASR-1.7B` | `main` native | `seedtts-zh` | C=32 non-stream | `2020/2020` (0 fail) | **CER 0.60%** | **75.53** | **353.59** | n/a | `0.420 / 0.417 / 0.554 s` |
| `Qwen/Qwen3-ASR-1.7B` | `main` native | `seedtts-en` | C=64 stream | `200/200` (0 fail) | **WER 1.21%** | **103.38** | **482.9** | `130.7 ms` | `0.543 / - / 0.778 s` |
| `MOSS-Transcribe-Diarize` | `main` native (PR `#5011` merged) | `movies800times` | C=16 non-stream | `800/800` (0 fail) | **CER 5.80%**, **cpCER 12.97%** | **8.01** | **92.63** | n/a | `1.991 / 1.620 / 4.599 s` |
| `MOSS-Transcribe-Diarize` | `main` native (PR `#5011` merged) | `movies800times` | C=16 stream | `800/800` (0 fail) | **CER 5.83%**, **cpCER 12.97%** | **10.74** | **124.32** | **`64.5 ms`** | `1.483 / 1.133 / 3.609 s` |
| `MOSS-Transcribe-Diarize` | `main` native (PR `#5011` merged) | `movies800times` | C=64 non-stream | `800/800` (0 fail) | **CER 5.80%**, **cpCER 13.08%** | **24.16** | **279.52** | n/a | `2.604 / 1.935 / 6.563 s` |
| `openai/whisper-large-v3` | **`upstream PR #5020 open`** | `seedtts-en` | C=32 non-stream | `1088/1088` (0 fail) | **WER 1.38%** | **4.57** | **21.63** | n/a | `6.960 / 6.932 / 9.249 s` |
| `openai/whisper-large-v3` | **`upstream PR #5020 open`** | `seedtts-zh` | C=32 non-stream | `2020/2020` (0 fail) | **CER 6.64%** | **3.50** | **16.37** | n/a | `9.126 / 9.046 / 12.116 s` |

> **48 GB Long-Audio Note**: On 40-minute meeting corpora (`aishell4-long`, `googletime`), `MOSS-Transcribe-Diarize` hits encoder HIP OOM at `--mem-fraction-static 0.8` (C=16) because static KV reserves `44.1 GiB`. Use `--mem-fraction-static 0.65` and lower concurrency—see [`recipes/moss-transcribe-diarize.md`](recipes/moss-transcribe-diarize.md).

### Text-to-Speech (TTS)

| Model | Upstream Status (2026-12-07) | Peak VRAM | Stream TTFA | Stream RTF | Non-Stream RTF | Round-Trip ASR (`Qwen3-ASR-0.6B`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen3-TTS-12Hz-0.6B-Base` | **`upstream PR #5036 open`** | `40.62 GiB` | `276–282 ms` | `0.584–0.588` | `0.665–0.667` | `0.00%` EN WER / `0.00%` ZH CER |
| `Qwen3-TTS-12Hz-1.7B-Base` | **`upstream PR #5036 open`** | `40.89 GiB` | `269–274 ms` | `0.651–0.656` | `0.744–0.764` | `0.00%` EN WER / `0.00%` ZH CER |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | **`upstream PR #5036 open`** | `42.00 GiB` | `194–245 ms` | `0.640–0.656` | `0.718–0.727` | `0.00%` EN WER / `0.00%` ZH CER |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | **`upstream PR #5036 open`** | `41.97 GiB` | `193–198 ms` | `0.639–0.649` | `0.735–0.751` | `0.00%` EN WER / `0.00%` ZH CER |

*(ROCm `sgl-omni check-gpu` / `gpu_compat` diagnostics verified on W7900D; `upstream PR #4994 open`.)*

---

## Quick Start

### 1. Prepare Your AMD ROCm Environment

See [`environments/README.md`](environments/README.md) for full bare-metal and Docker instructions. On an AMD RDNA 3 (`gfx1100`) ROCm 7.2.4 cloud container:

```bash
bash environments/gfx1100/setup_baremetal_rocm724.sh
```

### 2. Launch an Upstream Server Natively

Copy a recipe from [`recipes/`](recipes/README.md)—for example `Qwen3-ASR-0.6B` on 48 GB `gfx1100`:

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0
sgl-omni serve --model-path Qwen/Qwen3-ASR-0.6B --port 8000
```

### 3. Run the Engine-Agnostic Benchmark CLI

Install `rocm-omni-bench` in any Python 3.11+ environment (only installs `httpx`):

```bash
pip install -e .

# ASR benchmark (streaming SSE + WER/CER + TTFT + RTFx)
rocm-omni-bench asr \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-ASR-0.6B \
  --manifest data/seedtts_en.jsonl \
  --lang en --concurrency 32 --stream \
  --engine sglang-omni --engine-version 0.2.0 \
  --output results/qwen3_asr_0.6b.json

# Diarization benchmark (speaker tag validation + CER + cpCER + RTFx)
rocm-omni-bench diarize \
  --base-url http://127.0.0.1:8000 \
  --model OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --manifest data/movies800.jsonl \
  --lang zh --concurrency 16 --stream \
  --output results/moss_td.json

# TTS benchmark (WAV/PCM integrity + TTFA + RTF + RTFx)
rocm-omni-bench tts \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --manifest data/tts_prompts.jsonl \
  --stream --sample-rate 24000 \
  --output results/qwen3_tts.json

# Render one or more JSON runs into a leaderboard-ready Markdown table
rocm-omni-bench report results/*.json
```

### Manifest Format (JSONL)

- **ASR**: `{"id": "en_1", "audio": "clips/en_1.wav", "reference": "hello world", "language": "en"}` (`duration_s` auto-read from WAV header if omitted)
- **Diarization**: `{"id": "m1", "audio": "clips/m1.wav", "reference": "[0.00][S01] 你好[1.20] [1.50][S02] 欢迎[2.80]"}` (or `"reference_segments": [{"speaker": "S01", "text": "..."}]`)
- **TTS**: `{"id": "t1", "text": "Hello ROCm.", "voice": "ryan", "language": "English"}`

---

## Repository Layout

- [`bench/`](bench/) — Engine-agnostic OpenAI Audio benchmark CLI (`asr`, `diarize`, `tts`, `report`)
- [`tests/`](tests/) — Pure-CPU `pytest` suite using `httpx.MockTransport` (`pytest -q`)
- [`environments/`](environments/README.md) — `gfx1100` bare-metal setup, wave32 `sgl-kernel` patch, and ROCm Dockerfiles
- [`recipes/`](recipes/README.md) — Native copy-paste serve commands by model & VRAM tier (24G / 48G / 192G)
- [`docs/troubleshooting.md`](docs/troubleshooting.md) — Hardware-verified ROCm pitfalls & fixes

## License

[MIT](LICENSE)
