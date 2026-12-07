"""Async concurrency benchmark runners for ASR, diarization, and TTS."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

import httpx

from bench.client import AsrResponse, TtsResponse, synthesize_speech, transcribe_audio
from bench.datasets import AsrSample, DiarizeSample, TtsSample
from bench.metrics import (
    compute_cp_edits,
    compute_error_rate,
    group_by_speaker,
    parse_speaker_segments,
    summarize_series,
)

SCHEMA_VERSION = 1
_T = TypeVar("_T")
_R = TypeVar("_R")


async def _run_pool(
    samples: Sequence[_T],
    worker: Callable[[_T], Awaitable[_R]],
    *,
    concurrency: int,
    warmup: int,
) -> tuple[list[_R], float]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    for sample in samples[: min(warmup, len(samples))]:
        await worker(sample)

    sem = asyncio.Semaphore(concurrency)

    async def bounded(item: _T) -> _R:
        async with sem:
            return await worker(item)

    start = time.perf_counter()
    results = await asyncio.gather(*(bounded(s) for s in samples))
    wall_s = time.perf_counter() - start
    return list(results), wall_s


async def _with_client(
    client: httpx.AsyncClient | None,
    fn: Callable[[httpx.AsyncClient], Awaitable[_R]],
) -> _R:
    if client is not None:
        return await fn(client)
    async with httpx.AsyncClient() as owned:
        return await fn(owned)


async def run_asr_benchmark(
    samples: Sequence[AsrSample],
    *,
    base_url: str,
    model: str,
    metadata: dict[str, Any],
    lang: str = "en",
    concurrency: int = 1,
    warmup: int = 0,
    stream: bool = False,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    async def execute(http: httpx.AsyncClient) -> tuple[list[AsrResponse], float]:
        return await _run_pool(
            samples,
            lambda s: transcribe_audio(
                http,
                base_url,
                model,
                s.audio_path,
                language=s.language,
                response_format="json",
                stream=stream,
                api_key=api_key,
                timeout_s=timeout_s,
            ),
            concurrency=concurrency,
            warmup=warmup,
        )

    responses, wall_s = await _with_client(client, execute)

    latencies: list[float] = []
    ttfts_ms: list[float] = []
    rtfs: list[float] = []
    pairs: list[tuple[str, str]] = []
    total_audio_s = 0.0
    records: list[dict[str, Any]] = []

    for sample, resp in zip(samples, responses, strict=True):
        audio_s = sample.duration_s if sample.duration_s is not None else resp.reported_duration_s
        rtf = (resp.elapsed_s / audio_s) if (resp.ok and audio_s and audio_s > 0) else None
        if resp.ok:
            latencies.append(resp.elapsed_s)
            if resp.ttft_s is not None:
                ttfts_ms.append(resp.ttft_s * 1000.0)
            if audio_s and audio_s > 0:
                total_audio_s += audio_s
            if rtf is not None:
                rtfs.append(rtf)
            if sample.reference is not None:
                pairs.append((sample.reference, resp.text))
        records.append(
            {
                "id": sample.id,
                "ok": resp.ok,
                "http_status": resp.http_status,
                "elapsed_s": round(resp.elapsed_s, 6),
                "ttft_ms": round(resp.ttft_s * 1000.0, 3) if resp.ttft_s is not None else None,
                "audio_duration_s": round(audio_s, 4) if audio_s is not None else None,
                "rtf": round(rtf, 6) if rtf is not None else None,
                "reference": sample.reference,
                "hypothesis": resp.text,
                "error": resp.error,
            }
        )

    succeeded = sum(1 for r in responses if r.ok)
    failed = len(responses) - succeeded
    err = compute_error_rate(pairs, lang)

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "asr",
        "metadata": metadata,
        "config": {
            "base_url": base_url,
            "lang": lang,
            "concurrency": concurrency,
            "warmup": warmup,
            "stream": stream,
            "num_samples": len(samples),
        },
        "summary": {
            "total": len(samples),
            "succeeded": succeeded,
            "failed": failed,
            "wall_s": round(wall_s, 6),
            "throughput_rps": round(succeeded / wall_s, 4) if wall_s > 0 else None,
            "total_audio_s": round(total_audio_s, 4),
            "rtfx": (
                round(total_audio_s / wall_s, 4) if (wall_s > 0 and total_audio_s > 0) else None
            ),
            "latency_s": summarize_series(latencies),
            "ttft_ms": summarize_series(ttfts_ms),
            "rtf": summarize_series(rtfs),
            "error_rate_metric": err.metric,
            "error_rate": round(err.rate, 6) if err.rate is not None else None,
            "edit_distance": err.edits,
            "ref_units": err.ref_units,
        },
        "requests": records,
    }


async def run_diarize_benchmark(
    samples: Sequence[DiarizeSample],
    *,
    base_url: str,
    model: str,
    metadata: dict[str, Any],
    lang: str = "zh",
    concurrency: int = 1,
    warmup: int = 0,
    stream: bool = False,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    async def execute(http: httpx.AsyncClient) -> tuple[list[AsrResponse], float]:
        return await _run_pool(
            samples,
            lambda s: transcribe_audio(
                http,
                base_url,
                model,
                s.audio_path,
                language=s.language,
                response_format="verbose_json",
                stream=stream,
                api_key=api_key,
                timeout_s=timeout_s,
            ),
            concurrency=concurrency,
            warmup=warmup,
        )

    responses, wall_s = await _with_client(client, execute)

    latencies: list[float] = []
    ttfts_ms: list[float] = []
    rtfs: list[float] = []
    text_pairs: list[tuple[str, str]] = []
    cp_edits_total = 0
    cp_ref_units_total = 0
    parse_valid = 0
    parse_errors = 0
    total_audio_s = 0.0
    records: list[dict[str, Any]] = []

    for sample, resp in zip(samples, responses, strict=True):
        audio_s = sample.duration_s if sample.duration_s is not None else resp.reported_duration_s
        rtf = (resp.elapsed_s / audio_s) if (resp.ok and audio_s and audio_s > 0) else None
        parsed_segments = parse_speaker_segments(resp.text, resp.segments) if resp.ok else []
        hyp_speakers = group_by_speaker(parsed_segments)
        is_valid_diar = resp.ok and bool(parsed_segments)

        if resp.ok:
            latencies.append(resp.elapsed_s)
            if resp.ttft_s is not None:
                ttfts_ms.append(resp.ttft_s * 1000.0)
            if audio_s and audio_s > 0:
                total_audio_s += audio_s
            if rtf is not None:
                rtfs.append(rtf)
            if is_valid_diar:
                parse_valid += 1
            else:
                parse_errors += 1

            hyp_plain = (
                " ".join(seg.text for seg in parsed_segments) if parsed_segments else resp.text
            )
            if sample.reference_text is not None:
                text_pairs.append((sample.reference_text, hyp_plain))
            if sample.reference_speakers is not None:
                edits, units = compute_cp_edits(sample.reference_speakers, hyp_speakers, lang)
                cp_edits_total += edits
                cp_ref_units_total += units

        records.append(
            {
                "id": sample.id,
                "ok": resp.ok,
                "http_status": resp.http_status,
                "elapsed_s": round(resp.elapsed_s, 6),
                "ttft_ms": round(resp.ttft_s * 1000.0, 3) if resp.ttft_s is not None else None,
                "audio_duration_s": round(audio_s, 4) if audio_s is not None else None,
                "rtf": round(rtf, 6) if rtf is not None else None,
                "parse_valid": is_valid_diar,
                "detected_speakers": sorted(hyp_speakers.keys()),
                "hypothesis": resp.text,
                "error": resp.error,
            }
        )

    succeeded = sum(1 for r in responses if r.ok)
    failed = len(responses) - succeeded
    err = compute_error_rate(text_pairs, lang)
    cp_metric = "cpCER" if lang.lower().startswith("zh") else "cpWER"
    cp_rate = (cp_edits_total / cp_ref_units_total) if cp_ref_units_total > 0 else None

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "diarize",
        "metadata": metadata,
        "config": {
            "base_url": base_url,
            "lang": lang,
            "concurrency": concurrency,
            "warmup": warmup,
            "stream": stream,
            "num_samples": len(samples),
        },
        "summary": {
            "total": len(samples),
            "succeeded": succeeded,
            "failed": failed,
            "parse_valid": parse_valid,
            "parse_errors": parse_errors,
            "wall_s": round(wall_s, 6),
            "throughput_rps": round(succeeded / wall_s, 4) if wall_s > 0 else None,
            "total_audio_s": round(total_audio_s, 4),
            "rtfx": (
                round(total_audio_s / wall_s, 4) if (wall_s > 0 and total_audio_s > 0) else None
            ),
            "latency_s": summarize_series(latencies),
            "ttft_ms": summarize_series(ttfts_ms),
            "rtf": summarize_series(rtfs),
            "error_rate_metric": err.metric,
            "error_rate": round(err.rate, 6) if err.rate is not None else None,
            "cp_error_rate_metric": cp_metric,
            "cp_error_rate": round(cp_rate, 6) if cp_rate is not None else None,
            "cp_edit_distance": cp_edits_total,
            "cp_ref_units": cp_ref_units_total,
        },
        "requests": records,
    }


async def run_tts_benchmark(
    samples: Sequence[TtsSample],
    *,
    base_url: str,
    model: str,
    metadata: dict[str, Any],
    concurrency: int = 1,
    warmup: int = 0,
    stream: bool = False,
    response_format: str | None = None,
    sample_rate: int = 24000,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    fmt = response_format or ("pcm" if stream else "wav")

    async def execute(http: httpx.AsyncClient) -> tuple[list[TtsResponse], float]:
        return await _run_pool(
            samples,
            lambda s: synthesize_speech(
                http,
                base_url,
                model,
                s,
                response_format=fmt,
                stream=stream,
                sample_rate=sample_rate,
                api_key=api_key,
                timeout_s=timeout_s,
            ),
            concurrency=concurrency,
            warmup=warmup,
        )

    responses, wall_s = await _with_client(client, execute)

    latencies: list[float] = []
    ttfas_ms: list[float] = []
    rtfs: list[float] = []
    total_audio_s = 0.0
    audio_valid = 0
    audio_invalid = 0
    records: list[dict[str, Any]] = []

    for sample, resp in zip(samples, responses, strict=True):
        duration_s = resp.audio_check.duration_s if resp.audio_check else None
        rtf = (resp.elapsed_s / duration_s) if (resp.ok and duration_s and duration_s > 0) else None
        if resp.ok:
            audio_valid += 1
            latencies.append(resp.elapsed_s)
            if resp.ttfa_s is not None:
                ttfas_ms.append(resp.ttfa_s * 1000.0)
            if duration_s and duration_s > 0:
                total_audio_s += duration_s
            if rtf is not None:
                rtfs.append(rtf)
        else:
            audio_invalid += 1

        records.append(
            {
                "id": sample.id,
                "ok": resp.ok,
                "http_status": resp.http_status,
                "elapsed_s": round(resp.elapsed_s, 6),
                "ttfa_ms": round(resp.ttfa_s * 1000.0, 3) if resp.ttfa_s is not None else None,
                "chunks": resp.chunks,
                "byte_count": resp.audio_check.byte_count if resp.audio_check else 0,
                "sample_rate": resp.audio_check.sample_rate if resp.audio_check else None,
                "audio_duration_s": round(duration_s, 4) if duration_s is not None else None,
                "rtf": round(rtf, 6) if rtf is not None else None,
                "error": resp.error,
            }
        )

    succeeded = sum(1 for r in responses if r.ok)
    failed = len(responses) - succeeded

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "tts",
        "metadata": metadata,
        "config": {
            "base_url": base_url,
            "concurrency": concurrency,
            "warmup": warmup,
            "stream": stream,
            "response_format": fmt,
            "sample_rate": sample_rate,
            "num_samples": len(samples),
        },
        "summary": {
            "total": len(samples),
            "succeeded": succeeded,
            "failed": failed,
            "audio_valid": audio_valid,
            "audio_invalid": audio_invalid,
            "wall_s": round(wall_s, 6),
            "throughput_rps": round(succeeded / wall_s, 4) if wall_s > 0 else None,
            "total_audio_s": round(total_audio_s, 4),
            "rtfx": (
                round(total_audio_s / wall_s, 4) if (wall_s > 0 and total_audio_s > 0) else None
            ),
            "latency_s": summarize_series(latencies),
            "ttfa_ms": summarize_series(ttfas_ms),
            "rtf": summarize_series(rtfs),
        },
        "requests": records,
    }
