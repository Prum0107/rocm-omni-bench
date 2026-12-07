"""JSON persistence and leaderboard-ready Markdown rendering."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def write_json_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "n/a"


def _fmt_num(value: float | None, decimals: int = 2, suffix: str = "") -> str:
    return f"{value:.{decimals}f}{suffix}" if value is not None else "n/a"


def _fmt_lat_series(series: dict[str, float] | None, decimals: int = 3, suffix: str = "s") -> str:
    if not series:
        return "n/a"
    return (
        f"{series['mean']:.{decimals}f} / "
        f"{series['p50']:.{decimals}f} / "
        f"{series['p95']:.{decimals}f}{suffix}"
    )


def _hw_label(meta: dict[str, Any]) -> str:
    gpu = meta.get("gpu_name") or "unknown"
    arch = meta.get("gfx_arch")
    return f"{gpu} ({arch})" if arch else str(gpu)


def _engine_label(meta: dict[str, Any]) -> str:
    engine = meta.get("engine") or "unknown"
    version = meta.get("engine_version")
    return f"{engine} {version}" if version else str(engine)


def render_markdown_row(report: dict[str, Any]) -> str:
    """Render a single benchmark report as a GFM leaderboard table row."""
    task = report["task"]
    meta = report["metadata"]
    cfg = report["config"]
    summary = report["summary"]

    mode = "stream" if cfg.get("stream") else "non-stream"
    coverage = f"{summary['succeeded']}/{summary['total']} ({summary['failed']} fail)"
    base_cols = [
        f"`{meta.get('model', 'unknown')}`",
        _engine_label(meta),
        _hw_label(meta),
        f"C={cfg['concurrency']} ({mode})",
        coverage,
    ]

    if task == "asr":
        acc = f"{summary['error_rate_metric']} {_fmt_pct(summary.get('error_rate'))}"
        ttft = _fmt_lat_series(summary.get("ttft_ms"), decimals=1, suffix=" ms")
        lat = _fmt_lat_series(summary.get("latency_s"), decimals=3, suffix=" s")
        cols = base_cols + [
            acc,
            _fmt_num(summary.get("throughput_rps"), 2),
            _fmt_num(summary.get("rtfx"), 2),
            ttft,
            lat,
        ]
    elif task == "diarize":
        acc = (
            f"{summary['error_rate_metric']} {_fmt_pct(summary.get('error_rate'))} / "
            f"{summary['cp_error_rate_metric']} {_fmt_pct(summary.get('cp_error_rate'))}"
        )
        valid_str = f"{summary['parse_valid']}/{summary['succeeded']}"
        ttft = _fmt_lat_series(summary.get("ttft_ms"), decimals=1, suffix=" ms")
        lat = _fmt_lat_series(summary.get("latency_s"), decimals=3, suffix=" s")
        cols = base_cols + [
            acc,
            valid_str,
            _fmt_num(summary.get("throughput_rps"), 2),
            _fmt_num(summary.get("rtfx"), 2),
            ttft,
            lat,
        ]
    elif task == "tts":
        ttfa = _fmt_lat_series(summary.get("ttfa_ms"), decimals=1, suffix=" ms")
        rtf = (
            f"{summary['rtf']['mean']:.3f} / {summary['rtf']['p95']:.3f}"
            if summary.get("rtf")
            else "n/a"
        )
        lat = _fmt_lat_series(summary.get("latency_s"), decimals=3, suffix=" s")
        cols = base_cols + [
            f"{summary['audio_valid']}/{summary['total']}",
            ttfa,
            rtf,
            _fmt_num(summary.get("rtfx"), 2),
            lat,
        ]
    else:
        raise ValueError(f"Unsupported task: {task}")

    return "| " + " | ".join(cols) + " |"


_TASK_HEADERS: dict[str, list[str]] = {
    "asr": [
        "Model",
        "Engine",
        "Hardware",
        "Config",
        "Coverage",
        "Accuracy",
        "Throughput (req/s)",
        "RTFx",
        "TTFT mean/P50/P95",
        "Latency mean/P50/P95",
    ],
    "diarize": [
        "Model",
        "Engine",
        "Hardware",
        "Config",
        "Coverage",
        "Accuracy (ER / cpER)",
        "Valid Speaker Parse",
        "Throughput (req/s)",
        "RTFx",
        "TTFT mean/P50/P95",
        "Latency mean/P50/P95",
    ],
    "tts": [
        "Model",
        "Engine",
        "Hardware",
        "Config",
        "Coverage",
        "Audio Valid",
        "TTFA mean/P50/P95",
        "RTF mean/P95",
        "RTFx",
        "Latency mean/P50/P95",
    ],
}


def render_markdown_table(reports: Sequence[dict[str, Any]]) -> str:
    """Render one or more benchmark reports grouped by task into GFM tables."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        grouped.setdefault(report["task"], []).append(report)

    sections: list[str] = []
    for task, items in grouped.items():
        headers = _TASK_HEADERS[task]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *(render_markdown_row(item) for item in items),
        ]
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
