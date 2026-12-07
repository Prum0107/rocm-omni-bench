"""Unit tests for async HTTP client and benchmark runners using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path

import httpx
import pytest

from bench.datasets import AsrSample, DiarizeSample, TtsSample
from bench.metadata import collect_metadata
from bench.runner import run_asr_benchmark, run_diarize_benchmark, run_tts_benchmark


def _write_wav(path: Path, sample_rate: int = 16000, duration_s: float = 2.0) -> Path:
    nframes = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes)
    return path


def _wav_bytes(sample_rate: int = 24000, duration_s: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_s))
    return buf.getvalue()


def _meta(model: str) -> dict:
    return collect_metadata(
        engine="sglang-omni",
        engine_version="0.2.0",
        model=model,
        gpu_name="Radeon PRO W7900D",
        gfx_arch="gfx1100",
        vram_gib=47.98,
        rocm_version="7.2.4",
        probe_local=False,
    )


def test_asr_non_stream_and_error_handling(tmp_path: Path) -> None:
    audio_a = _write_wav(tmp_path / "a.wav", duration_s=2.0)
    audio_b = _write_wav(tmp_path / "b.wav", duration_s=3.0)
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        calls["count"] += 1
        # Warmup (call 1) + first sample (call 2) succeed; second sample (call 3) fails with 500.
        if calls["count"] <= 2:
            return httpx.Response(200, json={"text": "hello world", "usage": {"seconds": 2}})
        return httpx.Response(500, text="backend OOM")

    samples = [
        AsrSample(id="s0", audio_path=audio_a, reference="hello world", duration_s=2.0),
        AsrSample(id="s1", audio_path=audio_b, reference="goodbye", duration_s=3.0),
    ]

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_asr_benchmark(
                samples,
                base_url="http://mock.local",
                model="Qwen/Qwen3-ASR-0.6B",
                metadata=_meta("Qwen/Qwen3-ASR-0.6B"),
                lang="en",
                concurrency=1,
                warmup=1,
                stream=False,
                client=client,
            )

    report = asyncio.run(run())
    assert calls["count"] == 3  # 1 warmup + 2 measured requests
    assert report["summary"]["total"] == 2
    assert report["summary"]["succeeded"] == 1
    assert report["summary"]["failed"] == 1
    assert report["summary"]["error_rate_metric"] == "WER"
    assert report["summary"]["error_rate"] == 0.0
    assert report["summary"]["total_audio_s"] == pytest.approx(2.0)
    assert report["summary"]["rtfx"] > 0
    assert report["requests"][1]["ok"] is False
    assert report["requests"][1]["http_status"] == 500


def test_asr_stream_sse_records_ttft(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "clip.wav", duration_s=4.0)
    sse_body = (
        'data: {"type":"transcript.text.delta","delta":"How"}\n\n'
        'data: {"type":"transcript.text.delta","delta":" many cars?"}\n\n'
        'data: {"type":"transcript.text.done","text":"How many cars?","usage":{"seconds":4}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    samples = [AsrSample(id="s0", audio_path=audio, reference="How many cars?", duration_s=4.0)]

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_asr_benchmark(
                samples,
                base_url="http://mock.local",
                model="Qwen/Qwen3-ASR-1.7B",
                metadata=_meta("Qwen/Qwen3-ASR-1.7B"),
                lang="en",
                concurrency=1,
                stream=True,
                client=client,
            )

    report = asyncio.run(run())
    assert report["summary"]["succeeded"] == 1
    assert report["summary"]["error_rate"] == 0.0
    assert report["summary"]["ttft_ms"] is not None
    assert report["summary"]["ttft_ms"]["mean"] >= 0.0


def test_diarize_computes_cpcer_and_tracks_parse_errors(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "meeting.wav", duration_s=10.0)
    idx = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx["n"] += 1
        if idx["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "text": "[0.00][S02] 你好世界[4.00] [5.00][S01] 谢谢[9.00]",
                    "segments": [
                        {"id": 0, "start": 0.0, "end": 4.0, "text": "[S02]你好世界"},
                        {"id": 1, "start": 5.0, "end": 9.0, "text": "[S01]谢谢"},
                    ],
                    "duration": 10.0,
                },
            )
        return httpx.Response(200, json={"text": "没有说话人标签的输出", "duration": 10.0})

    samples = [
        DiarizeSample(
            id="d0",
            audio_path=audio,
            reference_speakers={"S01": "你好世界", "S02": "谢谢"},
            reference_text="你好世界 谢谢",
            duration_s=10.0,
        ),
        DiarizeSample(
            id="d1",
            audio_path=audio,
            reference_speakers={"S01": "没有说话人标签的输出"},
            reference_text="没有说话人标签的输出",
            duration_s=10.0,
        ),
    ]

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_diarize_benchmark(
                samples,
                base_url="http://mock.local",
                model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
                metadata=_meta("OpenMOSS-Team/MOSS-Transcribe-Diarize"),
                lang="zh",
                concurrency=1,
                client=client,
            )

    report = asyncio.run(run())
    assert report["summary"]["succeeded"] == 2
    assert report["summary"]["parse_valid"] == 1
    assert report["summary"]["parse_errors"] == 1
    assert report["summary"]["error_rate_metric"] == "CER"
    assert report["summary"]["error_rate"] == 0.0
    assert report["summary"]["cp_error_rate_metric"] == "cpCER"
    # d0 has 0 cp edits (swapped S01/S02); d1 failed speaker parsing so all 10 ref chars are edits.
    assert report["summary"]["cp_edit_distance"] == 10
    assert report["summary"]["cp_ref_units"] == 16
    assert report["summary"]["cp_error_rate"] == pytest.approx(10 / 16)


def test_tts_non_stream_wav_and_stream_pcm_validation() -> None:
    wav_payload = _wav_bytes(sample_rate=24000, duration_s=1.5)
    pcm_payload = b"\x00\x00" * 24000  # 1.0s at 24kHz 16-bit mono

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/speech"
        body = json.loads(request.content.decode("utf-8"))
        if body["stream"]:
            return httpx.Response(200, content=pcm_payload)
        if body["input"] == "bad":
            return httpx.Response(200, content=b"corrupt")
        return httpx.Response(200, content=wav_payload)

    async def run_both() -> tuple[dict, dict]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            non_stream = await run_tts_benchmark(
                [
                    TtsSample(id="ok", text="Hello ROCm", voice="ryan", language="English"),
                    TtsSample(id="bad", text="bad", voice="ryan"),
                ],
                base_url="http://mock.local",
                model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                metadata=_meta("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
                stream=False,
                client=client,
            )
            stream = await run_tts_benchmark(
                [TtsSample(id="s0", text="Hello stream", voice="ryan")],
                base_url="http://mock.local",
                model="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                metadata=_meta("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
                stream=True,
                sample_rate=24000,
                client=client,
            )
            return non_stream, stream

    non_stream_rep, stream_rep = asyncio.run(run_both())
    assert non_stream_rep["summary"]["audio_valid"] == 1
    assert non_stream_rep["summary"]["audio_invalid"] == 1
    assert non_stream_rep["summary"]["failed"] == 1
    assert non_stream_rep["summary"]["total_audio_s"] == pytest.approx(1.5)

    assert stream_rep["summary"]["audio_valid"] == 1
    assert stream_rep["summary"]["failed"] == 0
    assert stream_rep["summary"]["total_audio_s"] == pytest.approx(1.0)
    assert stream_rep["summary"]["ttfa_ms"] is not None
    assert stream_rep["summary"]["rtf"] is not None
