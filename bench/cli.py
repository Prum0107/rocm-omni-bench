"""Command-line interface for rocm-omni-bench."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench.datasets import (
    AsrSample,
    DiarizeSample,
    TtsSample,
    load_asr_manifest,
    load_diarize_manifest,
    load_tts_manifest,
    read_wav_duration_s,
)
from bench.metadata import collect_metadata
from bench.metrics import group_by_speaker, parse_speaker_segments
from bench.report import render_markdown_table, write_json_report
from bench.runner import run_asr_benchmark, run_diarize_benchmark, run_tts_benchmark


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL")
    parser.add_argument("--model", required=True, help="Model name passed to API and recorded")
    parser.add_argument("--concurrency", type=int, default=1, help="Max concurrent HTTP requests")
    parser.add_argument("--warmup", type=int, default=0, help="Warmup requests before timing")
    parser.add_argument("--stream", action="store_true", help="Enable streaming mode")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout (s)")
    parser.add_argument("--engine", default="sglang-omni", help="Serving engine name for metadata")
    parser.add_argument("--engine-version", default=None, help="Serving engine version or commit")
    parser.add_argument("--gpu", default=None, help="GPU marketing name override")
    parser.add_argument(
        "--gfx-arch", default=None, help="ROCm gfx architecture override (e.g. gfx1100)"
    )
    parser.add_argument("--vram-gib", type=float, default=None, help="GPU VRAM in GiB")
    parser.add_argument("--rocm-version", default=None, help="ROCm version override")
    parser.add_argument("--amdgpu-driver", default=None, help="AMDGPU kernel driver override")
    parser.add_argument("--serve-cmd", default=None, help="Native server launch command to record")
    parser.add_argument(
        "--no-local-probe", action="store_true", help="Skip local ROCm sysfs probing"
    )
    parser.add_argument("--output", type=Path, default=None, help="Write standardized JSON report")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocm-omni-bench",
        description="Engine-agnostic OpenAI-compatible audio benchmark suite for AMD ROCm.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_asr = sub.add_parser("asr", help="Benchmark /v1/audio/transcriptions (WER/CER, TTFT, RTFx)")
    _add_common_run_args(p_asr)
    p_asr.add_argument("--manifest", type=Path, default=None, help="Path to ASR JSONL manifest")
    p_asr.add_argument("--audio", type=Path, default=None, help="Single audio file for smoke test")
    p_asr.add_argument("--reference", default=None, help="Optional reference text for --audio")
    p_asr.add_argument("--lang", default="en", help="Language for WER (en) or CER (zh)")

    p_diar = sub.add_parser(
        "diarize", help="Benchmark speaker diarization (/v1/audio/transcriptions, cpCER, RTFx)"
    )
    _add_common_run_args(p_diar)
    p_diar.add_argument(
        "--manifest", type=Path, default=None, help="Path to diarization JSONL manifest"
    )
    p_diar.add_argument("--audio", type=Path, default=None, help="Single audio file for smoke test")
    p_diar.add_argument(
        "--reference", default=None, help="Optional speaker-tagged reference text for --audio"
    )
    p_diar.add_argument("--lang", default="zh", help="Language for CER/cpCER (zh) or WER/cpWER")

    p_tts = sub.add_parser("tts", help="Benchmark /v1/audio/speech (TTFA, RTF, audio integrity)")
    _add_common_run_args(p_tts)
    p_tts.add_argument("--manifest", type=Path, default=None, help="Path to TTS JSONL manifest")
    p_tts.add_argument("--text", default=None, help="Single input prompt for smoke test")
    p_tts.add_argument("--voice", default=None, help="Voice name for --text smoke mode")
    p_tts.add_argument("--language", default=None, help="Language hint for --text smoke mode")
    p_tts.add_argument("--instructions", default=None, help="VoiceDesign instructions for --text")
    p_tts.add_argument(
        "--response-format",
        default=None,
        choices=["wav", "pcm"],
        help="Requested audio format (default: pcm if --stream else wav)",
    )
    p_tts.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="Expected PCM sample rate in Hz for streaming duration calculation",
    )

    p_rep = sub.add_parser("report", help="Render JSON benchmark reports as Markdown tables")
    p_rep.add_argument("files", nargs="+", type=Path, help="Benchmark JSON report files")

    return parser


def _metadata_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return collect_metadata(
        engine=args.engine,
        model=args.model,
        engine_version=args.engine_version,
        gpu_name=args.gpu,
        gfx_arch=args.gfx_arch,
        vram_gib=args.vram_gib,
        rocm_version=args.rocm_version,
        amdgpu_driver=args.amdgpu_driver,
        serve_command=args.serve_cmd,
        probe_local=not args.no_local_probe,
    )


def _run_command(args: argparse.Namespace) -> dict[str, Any]:
    metadata = _metadata_from_args(args)

    if args.command == "asr":
        if args.manifest:
            samples = load_asr_manifest(args.manifest)
        elif args.audio:
            duration_s = read_wav_duration_s(args.audio) if args.audio.is_file() else None
            samples = [
                AsrSample(
                    id=args.audio.stem,
                    audio_path=args.audio,
                    reference=args.reference,
                    duration_s=duration_s,
                )
            ]
        else:
            raise ValueError("Provide either --manifest or --audio")
        return asyncio.run(
            run_asr_benchmark(
                samples,
                base_url=args.base_url,
                model=args.model,
                metadata=metadata,
                lang=args.lang,
                concurrency=args.concurrency,
                warmup=args.warmup,
                stream=args.stream,
                api_key=args.api_key,
                timeout_s=args.timeout,
            )
        )

    if args.command == "diarize":
        if args.manifest:
            samples = load_diarize_manifest(args.manifest)
        elif args.audio:
            duration_s = read_wav_duration_s(args.audio) if args.audio.is_file() else None
            ref_speakers = None
            ref_text = args.reference
            if args.reference:
                parsed = parse_speaker_segments(args.reference)
                if parsed:
                    ref_speakers = group_by_speaker(parsed)
                    ref_text = " ".join(seg.text for seg in parsed)
            samples = [
                DiarizeSample(
                    id=args.audio.stem,
                    audio_path=args.audio,
                    reference_speakers=ref_speakers,
                    reference_text=ref_text,
                    duration_s=duration_s,
                )
            ]
        else:
            raise ValueError("Provide either --manifest or --audio")
        return asyncio.run(
            run_diarize_benchmark(
                samples,
                base_url=args.base_url,
                model=args.model,
                metadata=metadata,
                lang=args.lang,
                concurrency=args.concurrency,
                warmup=args.warmup,
                stream=args.stream,
                api_key=args.api_key,
                timeout_s=args.timeout,
            )
        )

    if args.command == "tts":
        if args.manifest:
            samples = load_tts_manifest(args.manifest)
        elif args.text:
            samples = [
                TtsSample(
                    id="smoke_0",
                    text=args.text,
                    voice=args.voice,
                    language=args.language,
                    instructions=args.instructions,
                )
            ]
        else:
            raise ValueError("Provide either --manifest or --text")
        return asyncio.run(
            run_tts_benchmark(
                samples,
                base_url=args.base_url,
                model=args.model,
                metadata=metadata,
                concurrency=args.concurrency,
                warmup=args.warmup,
                stream=args.stream,
                response_format=args.response_format,
                sample_rate=args.sample_rate,
                api_key=args.api_key,
                timeout_s=args.timeout,
            )
        )

    raise ValueError(f"Unknown command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "report":
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.files]
        print(render_markdown_table(reports))
        return 0

    try:
        report = _run_command(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output:
        write_json_report(report, args.output)
    print(render_markdown_table([report]))
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
