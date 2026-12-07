"""Manifest loaders for ASR, diarization, and TTS benchmarks."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.metrics import group_by_speaker, parse_speaker_segments


@dataclass(frozen=True)
class AsrSample:
    id: str
    audio_path: Path
    reference: str | None = None
    language: str | None = None
    duration_s: float | None = None


@dataclass(frozen=True)
class DiarizeSample:
    id: str
    audio_path: Path
    reference_speakers: dict[str, str] | None = None
    reference_text: str | None = None
    language: str | None = None
    duration_s: float | None = None


@dataclass(frozen=True)
class TtsSample:
    id: str
    text: str
    voice: str | None = None
    language: str | None = None
    instructions: str | None = None
    reference_audio: str | None = None
    reference_text: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


def read_wav_duration_s(path: Path) -> float | None:
    """Read duration in seconds from a WAV header, or return None for non-WAV files."""
    if path.suffix.lower() != ".wav":
        return None
    with wave.open(str(path), "rb") as wf:
        framerate = wf.getframerate()
        return (wf.getnframes() / framerate) if framerate > 0 else None


def _resolve_audio(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)


def _read_jsonl(manifest_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{manifest_path}:{line_no}: expected JSON object")
            rows.append(item)
    if not rows:
        raise ValueError(f"{manifest_path}: manifest contains no samples")
    return rows


def load_asr_manifest(manifest_path: Path) -> list[AsrSample]:
    base_dir = manifest_path.parent
    samples: list[AsrSample] = []
    for idx, row in enumerate(_read_jsonl(manifest_path)):
        raw_audio = row.get("audio") or row.get("audio_path")
        if not raw_audio:
            raise ValueError(f"{manifest_path}: row {idx} missing 'audio' or 'audio_path'")
        audio_path = _resolve_audio(str(raw_audio), base_dir)
        duration_s = row.get("duration_s")
        if duration_s is None and audio_path.is_file():
            duration_s = read_wav_duration_s(audio_path)
        reference = row.get("reference") if "reference" in row else row.get("text")
        samples.append(
            AsrSample(
                id=str(row.get("id", f"asr_{idx}")),
                audio_path=audio_path,
                reference=str(reference) if reference is not None else None,
                language=row.get("language"),
                duration_s=float(duration_s) if duration_s is not None else None,
            )
        )
    return samples


def load_diarize_manifest(manifest_path: Path) -> list[DiarizeSample]:
    base_dir = manifest_path.parent
    samples: list[DiarizeSample] = []
    for idx, row in enumerate(_read_jsonl(manifest_path)):
        raw_audio = row.get("audio") or row.get("audio_path")
        if not raw_audio:
            raise ValueError(f"{manifest_path}: row {idx} missing 'audio' or 'audio_path'")
        audio_path = _resolve_audio(str(raw_audio), base_dir)
        duration_s = row.get("duration_s")
        if duration_s is None and audio_path.is_file():
            duration_s = read_wav_duration_s(audio_path)

        ref_speakers: dict[str, str] | None = None
        ref_text: str | None = None
        if "reference_segments" in row:
            parsed = parse_speaker_segments("", row["reference_segments"])
            ref_speakers = group_by_speaker(parsed)
            ref_text = " ".join(seg.text for seg in parsed)
        elif "reference" in row and row["reference"] is not None:
            raw_ref = str(row["reference"])
            parsed = parse_speaker_segments(raw_ref)
            if parsed:
                ref_speakers = group_by_speaker(parsed)
                ref_text = " ".join(seg.text for seg in parsed)
            else:
                ref_text = raw_ref

        samples.append(
            DiarizeSample(
                id=str(row.get("id", f"diarize_{idx}")),
                audio_path=audio_path,
                reference_speakers=ref_speakers,
                reference_text=ref_text,
                language=row.get("language"),
                duration_s=float(duration_s) if duration_s is not None else None,
            )
        )
    return samples


def load_tts_manifest(manifest_path: Path) -> list[TtsSample]:
    samples: list[TtsSample] = []
    for idx, row in enumerate(_read_jsonl(manifest_path)):
        text = row.get("text") if "text" in row else row.get("input")
        if not text:
            raise ValueError(f"{manifest_path}: row {idx} missing 'text' or 'input'")
        extra_body = dict(row.get("extra_body", {}))
        samples.append(
            TtsSample(
                id=str(row.get("id", f"tts_{idx}")),
                text=str(text),
                voice=row.get("voice"),
                language=row.get("language"),
                instructions=row.get("instructions"),
                reference_audio=row.get("reference_audio") or row.get("ref_audio"),
                reference_text=row.get("reference_text") or row.get("ref_text"),
                extra_body=extra_body,
            )
        )
    return samples
