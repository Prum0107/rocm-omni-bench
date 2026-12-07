#!/usr/bin/env bash
# Reproducible bare-metal / cloud-container setup for AMD RDNA 3 (gfx1100: Radeon PRO W7900 /
# W7900D 48 GB, RX 7900 XTX 24 GB) on ROCm 7.2.4 + Python 3.12 + SGLang 0.5.23 + SGLang-Omni.
#
# Verified on 1x AMD Radeon PRO W7900D (gfx1100, Ubuntu 24.04.4, ROCm 7.2.4, PyTorch 2.10.0+rocm7.2.4,
# Triton 3.6.0+rocm7.2.4, Python 3.12.3). RX 7900 XTX shares gfx1100 ISA (pending hardware test).
#
# Optional environment overrides:
#   VENV_DIR=/opt/venv
#   SGLANG_OMNI_DIR=/workspace/sglang-omni
#   DEPS_BUILD_DIR=/tmp/rocm-gfx1100-build
#   WHEEL_DIR=""                     # If set and contains prebuilt sglang_kernel + amd_aiter wheels, skips source build
#   PIP_INDEX_URL=https://pypi.org/simple   # Mainland China: https://pypi.tuna.tsinghua.edu.cn/simple
#   MAX_JOBS=16
#   INSTALL_AUDIO_EXTRAS=1           # Installs modelscope, onnx, qwen-tts, openai-whisper

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-/opt/venv}"
PYTHON="${VENV_DIR}/bin/python3"
PIP="${VENV_DIR}/bin/pip"
SGLANG_OMNI_DIR="${SGLANG_OMNI_DIR:-/workspace/sglang-omni}"
DEPS_BUILD_DIR="${DEPS_BUILD_DIR:-/tmp/rocm-gfx1100-build}"
WHEEL_DIR="${WHEEL_DIR:-}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
MAX_JOBS="${MAX_JOBS:-16}"
INSTALL_AUDIO_EXTRAS="${INSTALL_AUDIO_EXTRAS:-1}"

SGLANG_TAG="${SGLANG_TAG:-v0.5.23}"
AITER_COMMIT="${AITER_COMMIT:-c16d44b9}"
ROCM_DEPS="${SCRIPT_DIR}/rocm_deps.txt"
SGL_KERNEL_PATCH="${SCRIPT_DIR}/sgl-kernel-gfx1100.sh"
CONSTRAINTS="/tmp/rocm_constraints.txt"

echo "=== [1/5] Checking ROCm Python venv & pinning preinstalled ROCm wheels ==="
if [[ ! -x "${PYTHON}" ]]; then
  echo "ERROR: Expected Python venv at ${PYTHON}" >&2
  exit 1
fi

"${PYTHON}" - <<'PY' > "${CONSTRAINTS}"
import importlib.metadata as m

for pkg in ("torch", "torchaudio", "torchvision", "triton"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY
echo "Pinned ROCm constraints (${CONSTRAINTS}):"
cat "${CONSTRAINTS}"

echo "=== [2/5] Installing system audio libraries (ffmpeg, libsndfile1, sox) ==="
if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq ffmpeg libsndfile1 sox >/dev/null
fi

echo "=== [3/5] Installing uv, sglang==0.5.23, and platform-neutral runtime deps ==="
export PIP_INDEX_URL
export UV_DEFAULT_INDEX="${PIP_INDEX_URL}"
export UV_PYTHON="${PYTHON}"

"${PIP}" install -q uv wheel
UV="${VENV_DIR}/bin/uv"

"${UV}" pip install --python "${PYTHON}" --no-deps "sglang==0.5.23"
"${UV}" pip install --python "${PYTHON}" -c "${CONSTRAINTS}" -r "${ROCM_DEPS}" pybind11

if [[ "${INSTALL_AUDIO_EXTRAS}" == "1" ]]; then
  "${UV}" pip install --python "${PYTHON}" -c "${CONSTRAINTS}" \
    modelscope onnx qwen-tts openai-whisper
fi

echo "=== [4/5] Installing gfx1100 sgl-kernel & Triton-only aiter ==="
SGL_KERNEL_WHL="${WHEEL_DIR}/sglang_kernel-0.4.10-cp312-cp312-linux_x86_64.whl"
AITER_WHL="${WHEEL_DIR}/amd_aiter-0.0.0-cp312-cp312-linux_x86_64.whl"

if [[ -n "${WHEEL_DIR}" && -f "${SGL_KERNEL_WHL}" ]]; then
  echo "Restoring prebuilt sgl-kernel wheel from ${SGL_KERNEL_WHL}..."
  "${UV}" pip install --python "${PYTHON}" --no-deps --force-reinstall "${SGL_KERNEL_WHL}"
else
  echo "Building sgl-kernel from sgl-project/sglang@${SGLANG_TAG} for gfx1100..."
  mkdir -p "${DEPS_BUILD_DIR}"
  if [[ ! -d "${DEPS_BUILD_DIR}/sglang" ]]; then
    git clone --depth 1 --branch "${SGLANG_TAG}" https://github.com/sgl-project/sglang.git "${DEPS_BUILD_DIR}/sglang"
  fi
  sh "${SGL_KERNEL_PATCH}" "${DEPS_BUILD_DIR}/sglang/python/sglang/kernels/aot/setup_rocm.py"
  (
    cd "${DEPS_BUILD_DIR}/sglang/python/sglang/kernels/aot"
    AMDGPU_TARGET=gfx1100 PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS="${MAX_JOBS}" \
      "${PIP}" install --no-cache-dir --no-deps --no-build-isolation .
  )
fi

if [[ -n "${WHEEL_DIR}" && -f "${AITER_WHL}" ]]; then
  echo "Restoring prebuilt Triton-only aiter wheel from ${AITER_WHL}..."
  "${UV}" pip install --python "${PYTHON}" --no-deps --force-reinstall "${AITER_WHL}"
else
  echo "Installing Triton-only ROCm/aiter@${AITER_COMMIT} for gfx1100..."
  mkdir -p "${DEPS_BUILD_DIR}"
  if [[ ! -d "${DEPS_BUILD_DIR}/aiter" ]]; then
    git clone https://github.com/ROCm/aiter.git "${DEPS_BUILD_DIR}/aiter"
  fi
  git -C "${DEPS_BUILD_DIR}/aiter" checkout "${AITER_COMMIT}"
  (
    cd "${DEPS_BUILD_DIR}/aiter"
    AITER_TRITON_ONLY=1 AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx1100 \
      "${PIP}" install --no-cache-dir --no-deps --no-build-isolation -e .
  )
fi

if [[ -d "${SGLANG_OMNI_DIR}" ]]; then
  echo "Installing editable sglang-omni from ${SGLANG_OMNI_DIR}..."
  "${UV}" pip install --python "${PYTHON}" --no-deps --no-build-isolation -e "${SGLANG_OMNI_DIR}"
else
  echo "NOTE: ${SGLANG_OMNI_DIR} not found yet; clone sgl-project/sglang-omni and install with:"
  echo "  ${UV} pip install --python ${PYTHON} --no-deps --no-build-isolation -e /path/to/sglang-omni"
fi

echo "=== [5/5] Verifying ROCm imports (SGLANG_USE_AITER=0) ==="
SGLANG_USE_AITER=0 "${PYTHON}" - <<'PY'
import torch
import triton
import sglang
import sgl_kernel
import aiter

props = torch.cuda.get_device_properties(0)
print(f"GPU:        {props.name} ({props.gcnArchName}, {props.total_memory / 1024**3:.2f} GiB)")
print(f"PyTorch:    {torch.__version__} (HIP {torch.version.hip})")
print(f"Triton:     {triton.__version__}")
print(f"SGLang:     {sglang.__version__}")
print(f"sgl_kernel: {getattr(sgl_kernel, '__version__', 'installed')} ({sgl_kernel.__file__})")
print(f"aiter:      {aiter.__file__}")
try:
    import sglang_omni
    print(f"sglang_omni:{sglang_omni.__file__}")
except ImportError:
    print("sglang_omni: not installed yet")
PY

echo ""
echo "Setup complete. Before serving on RDNA 3 (gfx1100), export:"
echo "  export SGLANG_USE_AITER=0"
echo "  export TORCH_BLAS_PREFER_HIPBLASLT=0"
