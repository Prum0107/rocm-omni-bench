"""Environment metadata collection for reproducible benchmark reports."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TRACKED_ENV_VARS = (
    "SGLANG_USE_AITER",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "TORCH_BLAS_PREFER_HIPBLASLT",
    "HF_ENDPOINT",
)


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    value = path.read_text(encoding="utf-8").strip()
    return value or None


def _probe_rocminfo() -> tuple[str | None, str | None]:
    """Return (gfx_arch, marketing_name) from rocminfo if available."""
    rocminfo = shutil.which("rocminfo")
    if not rocminfo:
        return None, None
    proc = subprocess.run([rocminfo], capture_output=True, text=True, timeout=5)
    if proc.returncode != 0:
        return None, None
    gfx_match = re.search(r"Name:\s+(gfx\w+)", proc.stdout)
    mkt_match = re.search(r"Marketing Name:\s+(.+)", proc.stdout)
    gfx_arch = gfx_match.group(1).strip() if gfx_match else None
    marketing = mkt_match.group(1).strip() if mkt_match else None
    return gfx_arch, marketing


def collect_metadata(
    *,
    engine: str,
    model: str,
    engine_version: str | None = None,
    gpu_name: str | None = None,
    gfx_arch: str | None = None,
    vram_gib: float | None = None,
    rocm_version: str | None = None,
    amdgpu_driver: str | None = None,
    serve_command: str | None = None,
    probe_local: bool = True,
) -> dict[str, Any]:
    """Collect benchmark provenance metadata; CLI overrides always take precedence."""
    probed_rocm: str | None = None
    probed_driver: str | None = None
    probed_gfx: str | None = None
    probed_gpu: str | None = None

    if probe_local and platform.system() == "Linux":
        probed_rocm = _read_text(Path("/opt/rocm/.info/version"))
        probed_driver = _read_text(Path("/sys/module/amdgpu/version"))
        if gfx_arch is None or gpu_name is None:
            probed_gfx, probed_gpu = _probe_rocminfo()

    env_vars = {key: os.environ[key] for key in _TRACKED_ENV_VARS if key in os.environ}

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host_os": platform.platform(),
        "python_version": platform.python_version(),
        "gpu_name": gpu_name or probed_gpu,
        "gfx_arch": gfx_arch or probed_gfx,
        "vram_gib": vram_gib,
        "rocm_version": rocm_version or probed_rocm,
        "amdgpu_driver": amdgpu_driver or probed_driver,
        "engine": engine,
        "engine_version": engine_version,
        "model": model,
        "serve_command": serve_command,
        "env_vars": env_vars,
    }
