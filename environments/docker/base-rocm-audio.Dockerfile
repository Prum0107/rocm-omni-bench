# syntax=docker/dockerfile:1.7
# STATUS: UNTESTED — pending first Linux/AMD x86_64 host `docker build` verification.
#
# Base ROCm + Audio system layer for AMD ROCm Omni multimodal benchmarks.
# Preserves the base image's ROCm PyTorch/Triton wheels via /etc/rocm_constraints.txt.

ARG ROCM_PYTORCH_IMAGE=rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0

FROM ${ROCM_PYTORCH_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        libsndfile1 \
        ninja-build \
        sox \
    && rm -rf /var/lib/apt/lists/*

# Pin inherited ROCm-coupled wheels so subsequent installs never pull CUDA PyTorch/Triton.
RUN python3 - <<'PY' > /etc/rocm_constraints.txt
import importlib.metadata as m

for pkg in ("torch", "torchaudio", "torchvision", "triton"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY

RUN python3 -m pip install --no-cache-dir uv wheel \
    && python3 -c "import torch; assert torch.version.hip, 'base image is not ROCm-enabled'"

WORKDIR /workspace
CMD ["/bin/bash"]
