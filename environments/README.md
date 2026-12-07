# AMD ROCm Environments & Container Recipes

This directory provides reproducible setups for running `SGLang-Omni` audio/multimodal workloads on AMD ROCm GPUs across two deployment modes:

| Target | Deployment Mode | Location | Status (2026-12-07) |
| --- | --- | --- | --- |
| **RDNA 3 (`gfx1100`)** — Radeon PRO W7900 / W7900D (48 GB) | Bare-metal / cloud container (no Docker-in-Docker) | `gfx1100/setup_baremetal_rocm724.sh` | **Verified on 1x W7900D** (ROCm 7.2.4, PyTorch 2.10.0, Python 3.12.3, SGLang 0.5.23) |
| **RDNA 3 (`gfx1100`)** — RX 7900 XTX (24 GB) | Bare-metal / cloud container | `gfx1100/setup_baremetal_rocm724.sh` | **Pending hardware test** (same `gfx1100` ISA; use 24 GB recipe flags) |
| **RDNA 3 (`gfx1100`)** | Host Docker build | `docker/base-rocm-audio.Dockerfile` + `docker/sglang-omni-gfx1100.Dockerfile` | **Untested** — pending first Linux/AMD host `docker build` verification |
| **CDNA 3 (`gfx942`)** — Instinct MI300X / MI308X (192 GB) | Upstream Docker image | Upstream `lmsysorg/sglang:v0.5.23-rocm720-mi30x` or `v0.5.23-rocm724-mi30x` | **Pending hardware test** |

## 1. Bare-Metal / Cloud Container (`gfx1100`)

Many AMD cloud GPU instances already boot inside a privileged ROCm container with `/opt/venv` pre-populated with ROCm `torch`/`torchaudio`/`torchvision`/`triton`, and do not allow nested Docker builds.

```bash
# Default (builds sgl-kernel for gfx1100 and Triton-only aiter from source):
bash environments/gfx1100/setup_baremetal_rocm724.sh

# Optional: mainland China PyPI mirror + custom venv / sglang-omni path:
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
VENV_DIR=/opt/venv \
SGLANG_OMNI_DIR=/workspace/sglang-omni \
bash environments/gfx1100/setup_baremetal_rocm724.sh

# Optional: fast restore if you cached prebuilt wheels from a prior run:
WHEEL_DIR=/root/w7900d-wheels bash environments/gfx1100/setup_baremetal_rocm724.sh
```

Always protect the preinstalled ROCm PyTorch/Triton wheels (handled automatically via `/tmp/rocm_constraints.txt`) and launch servers on RDNA 3 with:

```bash
export SGLANG_USE_AITER=0
export TORCH_BLAS_PREFER_HIPBLASLT=0
```

## 2. Host Docker Build (`gfx1100` — Untested)

> **Note**: Both Dockerfiles in `environments/docker/` mirror the verified W7900D bare-metal steps, but have **not yet been built on an x86_64 Linux/AMD host**. Pass `--build-arg ROCM_PYTORCH_IMAGE=...` to match your host AMDGPU kernel driver and ROCm minor version.

```bash
# 1. Build the base ROCm + audio system layer
docker build -f environments/docker/base-rocm-audio.Dockerfile \
  -t rocm-omni-bench/base-rocm-audio:rocm7.2.4 .

# 2. Build the gfx1100 SGLang-Omni runtime image
docker build -f environments/docker/sglang-omni-gfx1100.Dockerfile \
  -t rocm-omni-bench/sglang-omni:gfx1100-rocm7.2.4 .

# 3. Run with AMD GPU device passthrough
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host --shm-size=16g \
  -p 8000:8000 \
  rocm-omni-bench/sglang-omni:gfx1100-rocm7.2.4
```

## 3. CDNA 3 (`gfx942`: MI300X / MI308X — Pending Hardware Test)

For CDNA 3 hosts with Docker, start from upstream `sglang-omni`'s `docker/rocm.Dockerfile` with an official `mi30x` base image (no RDNA `sgl-kernel` wave32 patch required):

```bash
docker build -f docker/rocm.Dockerfile \
  --build-arg SGLANG_IMAGE=lmsysorg/sglang:v0.5.23-rocm724-mi30x@sha256:1b13282b1a9e19bf4cb90ad51065926000798fc46b9bf5d61fbc53a22acbb538 \
  -t sglang-omni:rocm-mi30x .
```
