from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rstt.core.config import WEB_DEFAULT_OVERRIDES, merged_defaults
from rstt.core.whisper import WhisperService


DEFAULTS = merged_defaults(WEB_DEFAULT_OVERRIDES)


class TranscriptionItem(BaseModel):
    job_id: int
    entry_id: int
    media_file_id: int
    file_path: str
    mime_type: str | None = None


class BatchRequest(BaseModel):
    items: list[TranscriptionItem] = Field(default_factory=list)


def ffmpeg_status() -> dict[str, Any]:
    ffmpeg_path = shutil.which("ffmpeg")
    return {"ok": bool(ffmpeg_path), "path": ffmpeg_path}


async def decode_media_file(file_path: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        file_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="ignore").strip() or "ffmpeg failed to decode the audio file."
        raise RuntimeError(detail)
    return stdout


def create_app(
    *,
    model_name: str = str(DEFAULTS["model"]),
    device: str = str(DEFAULTS["device"]),
    compute_type: str = str(DEFAULTS["compute_type"]),
    language: str = str(DEFAULTS["language"]),
    task: str = str(DEFAULTS["task"]),
    beam_size: int = int(DEFAULTS["beam_size"]),
    temperature: float = float(DEFAULTS["temperature"]),
    initial_prompt: str = str(DEFAULTS["initial_prompt"]),
    mic_gain: float = float(DEFAULTS["mic_gain"]),
    idle_shutdown_seconds: int = 20,
) -> FastAPI:
    app = FastAPI(title="RSTT Diary API", version="1.0.0")

    app.state.model_name = model_name
    app.state.device = device
    app.state.compute_type = compute_type
    app.state.language = language
    app.state.task = task
    app.state.beam_size = beam_size
    app.state.temperature = temperature
    app.state.initial_prompt = initial_prompt
    app.state.mic_gain = mic_gain
    app.state.idle_shutdown_seconds = idle_shutdown_seconds
    app.state.active_requests = 0
    app.state.has_processed_request = False
    app.state.last_activity_at = time.monotonic()

    @app.middleware("http")
    async def track_activity(request, call_next):
        app.state.active_requests += 1
        app.state.last_activity_at = time.monotonic()
        try:
            response = await call_next(request)
            return response
        finally:
            app.state.active_requests -= 1
            app.state.last_activity_at = time.monotonic()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        ffmpeg = ffmpeg_status()
        return {
            "ok": ffmpeg["ok"],
            "ffmpeg": ffmpeg,
            "model": app.state.model_name,
            "device": app.state.device,
            "idle_shutdown_seconds": app.state.idle_shutdown_seconds,
            "has_processed_request": app.state.has_processed_request,
        }

    @app.post("/transcribe")
    async def transcribe_batch(payload: BatchRequest) -> dict[str, Any]:
        ffmpeg = ffmpeg_status()
        if not ffmpeg["ok"]:
            raise RuntimeError("ffmpeg is not installed or not on PATH.")

        whisper_model, resolved_compute = await WhisperService.get_model_async(
            app.state.model_name,
            app.state.device,
            app.state.compute_type,
        )
        app.state.compute_type = resolved_compute

        results: list[dict[str, Any]] = []
        for item in payload.items:
            try:
                file_path = Path(item.file_path)
                if not file_path.exists():
                    raise FileNotFoundError(f"Audio file not found: {file_path}")
                pcm_bytes = await decode_media_file(str(file_path))
                transcript = await WhisperService.transcribe_pcm_async(
                    whisper_model,
                    pcm_bytes,
                    language=(app.state.language or "").strip() or None,
                    task=app.state.task or "transcribe",
                    beam_size=max(1, int(app.state.beam_size)),
                    temperature=float(app.state.temperature),
                    initial_prompt=(app.state.initial_prompt or "").strip() or None,
                    mic_gain=float(app.state.mic_gain),
                )
                results.append(
                    {
                        "job_id": item.job_id,
                        "success": True,
                        "transcript": transcript,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "job_id": item.job_id,
                        "success": False,
                        "error": str(exc),
                    }
                )

        app.state.has_processed_request = True
        app.state.last_activity_at = time.monotonic()
        return {"results": results}

    return app


app = create_app()
