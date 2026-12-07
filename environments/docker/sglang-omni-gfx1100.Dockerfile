# syntax=docker/dockerfile:1.7
# STATUS: UNTESTED — pending first Linux/AMD x86_64 host `docker build` verification.
#
# RDNA 3 (gfx1100: Radeon PRO W7900 / W7900D / RX 7900 XTX) image for SGLang-Omni.
# Mirrors the W7900D ROCm 7.2.4 bare-metal recipe:
#   - sglang==0.5.23 with gfx1100 wave32-patched sgl-kernel
#   - Triton-only ROCm/aiter@c16d44b9 (required for startup imports; runtime uses SGLANG_USE_AITER=0)
#   - Upstream sgl-project/sglang-omni installed editable without overwriting ROCm torch/triton

ARG BASE_IMAGE=rocm-omni-bench/base-rocm-audio:rocm7.2.4
FROM ${BASE_IMAGE}

ARG SGLANG_TAG=v0.5.23
ARG AITER_COMMIT=c16d44b9
ARG OMNI_REPO=https://github.com/sgl-project/sglang-omni.git
ARG OMNI_REF=main
ARG MAX_JOBS=16

ENV SGLANG_USE_AITER=0 \
    TORCH_BLAS_PREFER_HIPBLASLT=0 \
    SGLANG_OMNI_REPO_DIR=/workspace/sglang-omni

COPY environments/gfx1100/rocm_deps.txt /tmp/rocm_deps.txt
COPY environments/gfx1100/sgl-kernel-gfx1100.sh /tmp/sgl-kernel-gfx1100.sh

# 1. Install SGLang 0.5.23 + platform-neutral deps pinned against base ROCm wheels.
RUN uv pip install --system --no-deps "sglang==0.5.23" \
    && uv pip install --system -c /etc/rocm_constraints.txt -r /tmp/rocm_deps.txt pybind11 \
    && rm -f /tmp/rocm_deps.txt

# 2. Build wave32-patched sgl-kernel for gfx1100 from sglang@v0.5.23.
RUN git clone --depth 1 --branch "${SGLANG_TAG}" https://github.com/sgl-project/sglang.git /tmp/sglang \
    && sh /tmp/sgl-kernel-gfx1100.sh /tmp/sglang/python/sglang/kernels/aot/setup_rocm.py \
    && cd /tmp/sglang/python/sglang/kernels/aot \
    && AMDGPU_TARGET=gfx1100 PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS="${MAX_JOBS}" \
       python3 -m pip install --no-cache-dir --no-deps --no-build-isolation . \
    && rm -rf /tmp/sglang /tmp/sgl-kernel-gfx1100.sh

# 3. Install Triton-only aiter so sglang startup imports succeed cleanly on RDNA 3.
RUN git clone https://github.com/ROCm/aiter.git /opt/aiter \
    && git -C /opt/aiter checkout "${AITER_COMMIT}" \
    && cd /opt/aiter \
    && AITER_TRITON_ONLY=1 AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx1100 \
       python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e .

# 4. Install upstream SGLang-Omni cleanly without touching ROCm torch/triton.
RUN git clone "${OMNI_REPO}" "${SGLANG_OMNI_REPO_DIR}" \
    && git -C "${SGLANG_OMNI_REPO_DIR}" checkout --detach "${OMNI_REF}" \
    && uv pip install --system --no-deps --no-build-isolation -e "${SGLANG_OMNI_REPO_DIR}"

# 5. Install rocm-omni-bench CLI.
COPY pyproject.toml LICENSE README.md /workspace/rocm-omni-bench/
COPY bench /workspace/rocm-omni-bench/bench
RUN uv pip install --system --no-deps -e /workspace/rocm-omni-bench

WORKDIR ${SGLANG_OMNI_REPO_DIR}
CMD ["/bin/bash"]
