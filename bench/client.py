"""Engine-agnostic async HTTP client for OpenAI-compatible Audio APIs."""

from __future__ import annotations

import json
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from bench.datasets import TtsSample
from bench.metrics import AudioCheck, validate_pcm_bytes, validate_wav_bytes


@dataclass(frozen=True)
class AsrResponse:
    ok: bool
    http_status: int | None
    elapsed_s: float
    ttft_s: float | None
    text: str
    segments: list[dict[str, Any]] | None
    reported_duration_s: float | None
    error: str | None = None


@dataclass(frozen=True)
class TtsResponse:
    ok: bool
    http_status: int | None
    elapsed_s: float
    ttfa_s: float | None
    chunks: int
    audio_check: AudioCheck | None
    error: str | None = None


def _auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _extract_duration(payload: dict[str, Any]) -> float | None:
    if isinstance(payload.get("duration"), (int, float)):
        return float(payload["duration"])
    usage = payload.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("seconds"), (int, float)):
        return float(usage["seconds"])
    return None


async def transcribe_audio(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    audio_path: Path,
    *,
    language: str | None = None,
    response_format: str = "json",
    stream: bool = False,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> AsrResponse:
    """Call POST /v1/audio/transcriptions in non-streaming or SSE streaming mode."""
    url = f"{base_url.rstrip('/')}/v1/audio/transcriptions"
    audio_bytes = audio_path.read_bytes()
    mime_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"

    data: dict[str, str] = {"model": model}
    if language:
        data["language"] = language
    if stream:
        data["stream"] = "true"
    elif response_format:
        data["response_format"] = response_format

    files = {"file": (audio_path.name, audio_bytes, mime_type)}
    headers = _auth_headers(api_key)
    start = time.perf_counter()

    try:
        if stream:
            ttft_s: float | None = None
            deltas: list[str] = []
            done_text: str | None = None
            segments: list[dict[str, Any]] | None = None
            reported_duration: float | None = None

            async with client.stream(
                "POST",
                url,
                data=data,
                files=files,
                headers=headers,
                timeout=timeout_s,
            ) as resp:
                status = resp.status_code
                if status != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    return AsrResponse(
                        ok=False,
                        http_status=status,
                        elapsed_s=time.perf_counter() - start,
                        ttft_s=None,
                        text="",
                        segments=None,
                        reported_duration_s=None,
                        error=f"HTTP {status}: {body}",
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str or payload_str == "[DONE]":
                        continue
                    event = json.loads(payload_str)
                    event_type = event.get("type", "")
                    if event_type == "transcript.text.delta" or "delta" in event:
                        delta = str(event.get("delta", ""))
                        if delta:
                            if ttft_s is None:
                                ttft_s = time.perf_counter() - start
                            deltas.append(delta)
                    if event_type == "transcript.text.done" or (
                        "text" in event and "delta" not in event
                    ):
                        done_text = str(event.get("text", ""))
                        if done_text and ttft_s is None:
                            ttft_s = time.perf_counter() - start
                        if isinstance(event.get("segments"), list):
                            segments = event["segments"]
                        dur = _extract_duration(event)
                        if dur is not None:
                            reported_duration = dur

            text = done_text if done_text is not None else "".join(deltas)
            return AsrResponse(
                ok=True,
                http_status=200,
                elapsed_s=time.perf_counter() - start,
                ttft_s=ttft_s,
                text=text,
                segments=segments,
                reported_duration_s=reported_duration,
            )

        resp = await client.post(
            url,
            data=data,
            files=files,
            headers=headers,
            timeout=timeout_s,
        )
        elapsed_s = time.perf_counter() - start
        if resp.status_code != 200:
            return AsrResponse(
                ok=False,
                http_status=resp.status_code,
                elapsed_s=elapsed_s,
                ttft_s=None,
                text="",
                segments=None,
                reported_duration_s=None,
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
        body = resp.json()
        raw_segments = body.get("segments")
        return AsrResponse(
            ok=True,
            http_status=200,
            elapsed_s=elapsed_s,
            ttft_s=None,
            text=str(body.get("text", "")),
            segments=raw_segments if isinstance(raw_segments, list) else None,
            reported_duration_s=_extract_duration(body),
        )
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        return AsrResponse(
            ok=False,
            http_status=None,
            elapsed_s=time.perf_counter() - start,
            ttft_s=None,
            text="",
            segments=None,
            reported_duration_s=None,
            error=str(exc),
        )


def build_tts_payload(
    model: str,
    sample: TtsSample,
    *,
    response_format: str,
    stream: bool,
) -> dict[str, Any]:
    """Construct an OpenAI-compatible /v1/audio/speech JSON request body."""
    payload: dict[str, Any] = {
        "model": model,
        "input": sample.text,
        "response_format": response_format,
        "stream": stream,
    }
    if sample.voice:
        payload["voice"] = sample.voice
    if sample.language:
        payload["language"] = sample.language
    if sample.instructions:
        payload["instructions"] = sample.instructions
    if sample.reference_audio:
        payload["reference_audio"] = sample.reference_audio
    if sample.reference_text:
        payload["reference_text"] = sample.reference_text
    if sample.extra_body:
        payload.update(sample.extra_body)
    return payload


async def synthesize_speech(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    sample: TtsSample,
    *,
    response_format: str = "wav",
    stream: bool = False,
    sample_rate: int = 24000,
    channels: int = 1,
    sampwidth: int = 2,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> TtsResponse:
    """Call POST /v1/audio/speech in non-streaming or streaming mode and validate audio."""
    url = f"{base_url.rstrip('/')}/v1/audio/speech"
    payload = build_tts_payload(model, sample, response_format=response_format, stream=stream)
    headers = _auth_headers(api_key)
    start = time.perf_counter()

    try:
        if stream:
            ttfa_s: float | None = None
            chunks = 0
            buf = bytearray()
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=timeout_s,
            ) as resp:
                status = resp.status_code
                if status != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    return TtsResponse(
                        ok=False,
                        http_status=status,
                        elapsed_s=time.perf_counter() - start,
                        ttfa_s=None,
                        chunks=0,
                        audio_check=None,
                        error=f"HTTP {status}: {body}",
                    )
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if ttfa_s is None:
                        ttfa_s = time.perf_counter() - start
                    chunks += 1
                    buf.extend(chunk)
            elapsed_s = time.perf_counter() - start
            raw = bytes(buf)
            audio_check = (
                validate_wav_bytes(raw)
                if raw.startswith(b"RIFF")
                else validate_pcm_bytes(raw, sample_rate, channels=channels, sampwidth=sampwidth)
            )
            return TtsResponse(
                ok=audio_check.valid,
                http_status=200,
                elapsed_s=elapsed_s,
                ttfa_s=ttfa_s,
                chunks=chunks,
                audio_check=audio_check,
                error=audio_check.error,
            )

        resp = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
        elapsed_s = time.perf_counter() - start
        if resp.status_code != 200:
            return TtsResponse(
                ok=False,
                http_status=resp.status_code,
                elapsed_s=elapsed_s,
                ttfa_s=None,
                chunks=0,
                audio_check=None,
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
        raw = resp.content
        audio_check = (
            validate_wav_bytes(raw)
            if response_format == "wav" or raw.startswith(b"RIFF")
            else validate_pcm_bytes(raw, sample_rate, channels=channels, sampwidth=sampwidth)
        )
        return TtsResponse(
            ok=audio_check.valid,
            http_status=200,
            elapsed_s=elapsed_s,
            ttfa_s=None,
            chunks=1 if raw else 0,
            audio_check=audio_check,
            error=audio_check.error,
        )
    except httpx.HTTPError as exc:
        return TtsResponse(
            ok=False,
            http_status=None,
            elapsed_s=time.perf_counter() - start,
            ttfa_s=None,
            chunks=0,
            audio_check=None,
            error=str(exc),
        )
