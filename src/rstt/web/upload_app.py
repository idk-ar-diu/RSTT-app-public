import asyncio
import json
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rstt.core.config import BUILTIN_WHISPER_MODELS, WEB_DEFAULT_OVERRIDES, merged_defaults
from rstt.core.text import finalize_output_text, parse_rewrite_rules, remove_duplicate_neighbors
from rstt.core.whisper import WhisperService

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "upload_static"
INDEX_FILE = STATIC_DIR / "index.html"
DEFAULTS = merged_defaults(WEB_DEFAULT_OVERRIDES)
MERGE_MAX_GAP_SECONDS = 2
MERGE_TARGET_DURATION_SECONDS = 18.0
MERGE_TARGET_CHARS = 90
MERGE_PUNCTUATION = ".!?。！？"

app = FastAPI(title="RSTT Upload", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="upload-static")


def ffmpeg_status() -> dict:
    ffmpeg_path = shutil.which("ffmpeg")
    return {"ok": bool(ffmpeg_path), "path": ffmpeg_path}


def apply_text_rules(text: str, rewrite_rules: str, ensure_uppercase: bool, ensure_period: bool) -> str:
    return finalize_output_text(
        text,
        rewrite_rules=parse_rewrite_rules(rewrite_rules),
        ensure_uppercase=bool(ensure_uppercase),
        ensure_period=bool(ensure_period),
    )


def make_segment_payload(segment, rewrite_rules: str, ensure_uppercase: bool, ensure_period: bool) -> dict:
    segment.final_text = apply_text_rules(
        segment.raw_text,
        rewrite_rules,
        bool(ensure_uppercase),
        bool(ensure_period),
    )
    return asdict(segment)


def stream_json_line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def combine_clean_text(items: list[str]) -> str:
    return " ".join(remove_duplicate_neighbors(items)).strip()


def dedupe_timed_segments(segments: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    last_key = ""
    for segment in segments:
        text = (segment.get("final_text") or segment.get("raw_text") or "").strip()
        key = text.casefold()
        if not key:
            continue
        if key == last_key:
            continue
        cleaned.append(segment)
        last_key = key
    return cleaned


def merge_segment_group(segments: list[dict]) -> dict | None:
    if not segments:
        return None
    merged = {
        "start": float(segments[0]["start"]),
        "end": float(segments[-1]["end"]),
        "raw_text": combine_clean_text([segment["raw_text"] for segment in segments]),
        "final_text": combine_clean_text([segment["final_text"] for segment in segments]),
    }
    return merged


def should_flush_segment_group(group: list[dict], next_segment: dict | None = None) -> bool:
    if not group:
        return False
    merged = merge_segment_group(group)
    if merged is None:
        return False

    duration = float(merged["end"]) - float(merged["start"])
    final_text = str(merged["final_text"] or "")
    if duration >= MERGE_TARGET_DURATION_SECONDS:
        return True
    if len(final_text) >= MERGE_TARGET_CHARS:
        return True
    if final_text and final_text[-1] in MERGE_PUNCTUATION and duration >= 4.0:
        return True
    if next_segment is None:
        return True

    gap = float(next_segment["start"]) - float(group[-1]["end"])
    if gap > MERGE_MAX_GAP_SECONDS and duration >= 3.0:
        return True
    return False


def should_flush_stream_group(group: list[dict]) -> bool:
    if not group:
        return False
    merged = merge_segment_group(group)
    if merged is None:
        return False
    duration = float(merged["end"]) - float(merged["start"])
    final_text = str(merged["final_text"] or "")
    if duration >= MERGE_TARGET_DURATION_SECONDS:
        return True
    if len(final_text) >= MERGE_TARGET_CHARS:
        return True
    if final_text and final_text[-1] in MERGE_PUNCTUATION and duration >= 4.0:
        return True
    return False


def merge_timed_segments(segments: list[dict]) -> list[dict]:
    merged_segments: list[dict] = []
    buffer: list[dict] = []

    for index, segment in enumerate(segments):
        buffer.append(segment)
        next_segment = segments[index + 1] if index + 1 < len(segments) else None
        if should_flush_segment_group(buffer, next_segment):
            merged = merge_segment_group(buffer)
            if merged is not None:
                merged_segments.append(merged)
            buffer = []

    if buffer:
        merged = merge_segment_group(buffer)
        if merged is not None:
            merged_segments.append(merged)

    return dedupe_timed_segments(merged_segments)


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


@app.get("/api/health")
async def api_health():
    ffmpeg = ffmpeg_status()
    return {
        "ok": ffmpeg["ok"] and INDEX_FILE.exists(),
        "ffmpeg": ffmpeg,
        "index": {"ok": INDEX_FILE.exists(), "path": str(INDEX_FILE)},
        "available_models": list(BUILTIN_WHISPER_MODELS),
    }


@app.get("/")
async def index():
    if not INDEX_FILE.exists():
        return JSONResponse(status_code=500, content={"detail": "Missing src/rstt/web/upload_static/index.html"})
    return FileResponse(INDEX_FILE)


@app.get("/api/defaults")
async def defaults():
    return {**dict(DEFAULTS), "available_models": list(BUILTIN_WHISPER_MODELS)}


@app.post("/api/transcribe-upload")
async def transcribe_upload(
    audio_file: UploadFile = File(...),
    model: str = Form(DEFAULTS["model"]),
    device: str = Form(DEFAULTS["device"]),
    compute_type: str = Form(DEFAULTS["compute_type"]),
    language: str = Form(DEFAULTS["language"]),
    task: str = Form(DEFAULTS["task"]),
    beam_size: int = Form(DEFAULTS["beam_size"]),
    temperature: float = Form(DEFAULTS["temperature"]),
    initial_prompt: str = Form(DEFAULTS["initial_prompt"]),
    rewrite_rules: str = Form(DEFAULTS["rewrite_rules"]),
    mic_gain: float = Form(DEFAULTS["mic_gain"]),
    ensure_uppercase: bool = Form(DEFAULTS["ensure_uppercase"]),
    ensure_period: bool = Form(DEFAULTS["ensure_period"]),
):
    ffmpeg = ffmpeg_status()
    if not ffmpeg["ok"]:
        return JSONResponse(status_code=500, content={"detail": "ffmpeg is not installed or not on PATH."})

    filename = (audio_file.filename or "upload").strip()
    suffix = Path(filename).suffix or ".bin"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            while True:
                chunk = await audio_file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)

        pcm_bytes = await decode_media_file(str(temp_path))
        whisper_model, resolved_compute = await WhisperService.get_model_async(
            model.strip(),
            device.strip(),
            compute_type.strip(),
        )
        segments = await WhisperService.transcribe_pcm_segments_async(
            whisper_model,
            pcm_bytes,
            language=language.strip() or None,
            task=task.strip() or "transcribe",
            beam_size=max(1, int(beam_size)),
            temperature=float(temperature),
            initial_prompt=initial_prompt.strip() or None,
            mic_gain=float(mic_gain),
        )
        timed_segments = []
        for segment in segments:
            timed_segments.append(
                make_segment_payload(
                    segment,
                    rewrite_rules,
                    bool(ensure_uppercase),
                    bool(ensure_period),
                )
            )
        timed_segments = dedupe_timed_segments(timed_segments)
        timed_segments = merge_timed_segments(timed_segments)

        raw_text = combine_clean_text([segment["raw_text"] for segment in timed_segments])
        final_text = combine_clean_text([segment["final_text"] for segment in timed_segments])
        return {
            "filename": filename,
            "model": model.strip(),
            "device": device.strip(),
            "compute_type": resolved_compute,
            "language": language.strip(),
            "raw_text": raw_text,
            "text": final_text,
            "segments": timed_segments,
        }
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    finally:
        await audio_file.close()
        if "temp_path" in locals() and temp_path.exists():
            temp_path.unlink(missing_ok=True)


@app.post("/api/transcribe-upload-stream")
async def transcribe_upload_stream(
    audio_file: UploadFile = File(...),
    model: str = Form(DEFAULTS["model"]),
    device: str = Form(DEFAULTS["device"]),
    compute_type: str = Form(DEFAULTS["compute_type"]),
    language: str = Form(DEFAULTS["language"]),
    task: str = Form(DEFAULTS["task"]),
    beam_size: int = Form(DEFAULTS["beam_size"]),
    temperature: float = Form(DEFAULTS["temperature"]),
    initial_prompt: str = Form(DEFAULTS["initial_prompt"]),
    rewrite_rules: str = Form(DEFAULTS["rewrite_rules"]),
    mic_gain: float = Form(DEFAULTS["mic_gain"]),
    ensure_uppercase: bool = Form(DEFAULTS["ensure_uppercase"]),
    ensure_period: bool = Form(DEFAULTS["ensure_period"]),
):
    ffmpeg = ffmpeg_status()
    if not ffmpeg["ok"]:
        return JSONResponse(status_code=500, content={"detail": "ffmpeg is not installed or not on PATH."})

    filename = (audio_file.filename or "upload").strip()
    suffix = Path(filename).suffix or ".bin"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            while True:
                chunk = await audio_file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)

        pcm_bytes = await decode_media_file(str(temp_path))
        whisper_model, resolved_compute = await WhisperService.get_model_async(
            model.strip(),
            device.strip(),
            compute_type.strip(),
        )
        await audio_file.close()
    except Exception as exc:
        await audio_file.close()
        if "temp_path" in locals() and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    def generate():
        final_text_parts = []
        raw_text_parts = []
        last_segment_key = None
        pending_segments: list[dict] = []
        try:
            yield stream_json_line(
                {
                    "type": "meta",
                    "filename": filename,
                    "model": model.strip(),
                    "device": device.strip(),
                    "compute_type": resolved_compute,
                    "language": language.strip(),
                }
            )
            for segment in WhisperService.transcribe_pcm_segments_iter(
                whisper_model,
                pcm_bytes,
                language=language.strip() or None,
                task=task.strip() or "transcribe",
                beam_size=max(1, int(beam_size)),
                temperature=float(temperature),
                initial_prompt=initial_prompt.strip() or None,
                mic_gain=float(mic_gain),
            ):
                payload = make_segment_payload(
                    segment,
                    rewrite_rules,
                    bool(ensure_uppercase),
                    bool(ensure_period),
                )
                segment_key = (payload["final_text"] or payload["raw_text"] or "").strip().casefold()
                if segment_key and segment_key == last_segment_key:
                    continue
                last_segment_key = segment_key
                pending_segments.append(payload)
                if should_flush_stream_group(pending_segments):
                    merged = merge_segment_group(pending_segments)
                    pending_segments = []
                    if merged is None:
                        continue
                    raw_text_parts.append(merged["raw_text"])
                    final_text_parts.append(merged["final_text"])
                    yield stream_json_line({"type": "segment", "segment": merged})
            if pending_segments:
                merged = merge_segment_group(pending_segments)
                if merged is not None:
                    raw_text_parts.append(merged["raw_text"])
                    final_text_parts.append(merged["final_text"])
                    yield stream_json_line({"type": "segment", "segment": merged})
            yield stream_json_line(
                {
                    "type": "done",
                    "raw_text": combine_clean_text(raw_text_parts),
                    "text": combine_clean_text(final_text_parts),
                }
            )
        except Exception as exc:
            yield stream_json_line({"type": "error", "detail": str(exc)})
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return StreamingResponse(generate(), media_type="application/x-ndjson")
