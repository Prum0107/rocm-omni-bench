"""Unit tests for manifests, JSON persistence, Markdown rendering, and CLI."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from bench.cli import main
from bench.datasets import load_asr_manifest, load_diarize_manifest, load_tts_manifest
from bench.report import render_markdown_table, write_json_report


def _create_wav(path: Path, sample_rate: int = 16000, duration_s: float = 1.5) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_s))


def test_manifest_loaders_resolve_relative_paths_and_durations(tmp_path: Path) -> None:
    _create_wav(tmp_path / "sample.wav", duration_s=1.5)

    asr_manifest = tmp_path / "asr.jsonl"
    asr_manifest.write_text(
        json.dumps({"id": "a1", "audio": "sample.wav", "reference": "hello"}) + "\n",
        encoding="utf-8",
    )
    asr_samples = load_asr_manifest(asr_manifest)
    assert len(asr_samples) == 1
    assert asr_samples[0].audio_path == tmp_path / "sample.wav"
    assert asr_samples[0].duration_s == pytest.approx(1.5)

    diar_manifest = tmp_path / "diar.jsonl"
    diar_manifest.write_text(
        json.dumps(
            {
                "id": "d1",
                "audio": "sample.wav",
                "reference": "[0.00][S01] 你好[0.50] [0.60][S02] 欢迎[1.20]",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    diar_samples = load_diarize_manifest(diar_manifest)
    assert diar_samples[0].reference_speakers == {"S01": "你好", "S02": "欢迎"}

    tts_manifest = tmp_path / "tts.jsonl"
    tts_manifest.write_text(
        json.dumps({"id": "t1", "text": "Hello", "voice": "ryan", "extra_body": {"seed": 42}})
        + "\n",
        encoding="utf-8",
    )
    tts_samples = load_tts_manifest(tts_manifest)
    assert tts_samples[0].voice == "ryan"
    assert tts_samples[0].extra_body == {"seed": 42}


def test_report_markdown_rendering_and_cli_report_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asr_report = {
        "schema_version": 1,
        "task": "asr",
        "metadata": {
            "model": "Qwen/Qwen3-ASR-0.6B",
            "engine": "sglang-omni",
            "engine_version": "0.2.0",
            "gpu_name": "Radeon PRO W7900D",
            "gfx_arch": "gfx1100",
        },
        "config": {"concurrency": 32, "stream": False},
        "summary": {
            "total": 1088,
            "succeeded": 1088,
            "failed": 0,
            "error_rate_metric": "WER",
            "error_rate": 0.0161,
            "throughput_rps": 104.03,
            "rtfx": 492.68,
            "ttft_ms": None,
            "latency_s": {"mean": 0.303, "p50": 0.301, "p95": 0.392},
        },
    }
    tts_report = {
        "schema_version": 1,
        "task": "tts",
        "metadata": {
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "engine": "sglang-omni",
            "engine_version": "0.2.0",
            "gpu_name": "Radeon PRO W7900D",
            "gfx_arch": "gfx1100",
        },
        "config": {"concurrency": 1, "stream": True},
        "summary": {
            "total": 3,
            "succeeded": 3,
            "failed": 0,
            "audio_valid": 3,
            "ttfa_ms": {"mean": 226.7, "p50": 241.0, "p95": 244.6},
            "rtf": {"mean": 0.647, "p50": 0.645, "p95": 0.655},
            "rtfx": 1.54,
            "latency_s": {"mean": 3.437, "p50": 3.622, "p95": 3.754},
        },
    }

    p_asr = tmp_path / "asr.json"
    p_tts = tmp_path / "tts.json"
    write_json_report(asr_report, p_asr)
    write_json_report(tts_report, p_tts)

    md = render_markdown_table([asr_report, tts_report])
    assert "`Qwen/Qwen3-ASR-0.6B`" in md
    assert "WER 1.61%" in md
    assert "492.68" in md
    assert "`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`" in md
    assert "226.7 / 241.0 / 244.6 ms" in md

    rc = main(["report", str(p_asr), str(p_tts)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Radeon PRO W7900D (gfx1100)" in out


def test_cli_returns_exit_2_when_input_missing(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["asr", "--base-url", "http://127.0.0.1:8000", "--model", "test-model"])
    assert rc == 2
    assert "Provide either --manifest or --audio" in capsys.readouterr().err
