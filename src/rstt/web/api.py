import asyncio
import json
import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rstt.core.audio import SAMPLE_RATE
from rstt.core.config import BUILTIN_WHISPER_MODELS, WEB_DEFAULT_OVERRIDES, merged_defaults
from rstt.core.models import TranscriptResult
from rstt.core.segmentation import SpeechSegmenter
from rstt.core.text import finalize_output_text, parse_rewrite_rules, trim_history
from rstt.core.whisper import WhisperService

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
FRAME_MS = 20
FRAME_BYTES = int(SAMPLE_RATE * (FRAME_MS / 1000.0) * 2)
DEFAULTS = merged_defaults(WEB_DEFAULT_OVERRIDES)

app = FastAPI(title="RSTT Web", version="3.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@dataclass
class SessionState:
    cfg: dict = field(default_factory=lambda: dict(DEFAULTS))
    started: bool = False
    ended: bool = False
    muted: bool = False
    ffmpeg: asyncio.subprocess.Process | None = None
    decoder_task: asyncio.Task | None = None
    whisper_model = None
    rewrite_rules: list[tuple[str, str]] = field(default_factory=list)
    context_prompt: str = ""
    history: list[str] = field(default_factory=list)
    segmenter: SpeechSegmenter | None = None
    manual_buffer: bytearray = field(default_factory=bytearray)
    last_partial_text: str = ""
    last_partial_at: float = 0.0


def ffmpeg_status() -> dict:
    ffmpeg_path = shutil.which("ffmpeg")
    return {"ok": bool(ffmpeg_path), "path": ffmpeg_path}


def merge_config(payload: dict) -> dict:
    cfg = dict(DEFAULTS)
    for key in DEFAULTS:
        if key in payload:
            cfg[key] = payload[key]
    cfg["device"] = str(cfg["device"] or "cpu").strip().lower()
    cfg["compute_type"] = str(cfg["compute_type"] or "default").strip().lower()
    cfg["mode"] = str(cfg["mode"] or "auto").strip().lower()
    return cfg


def validate_config(cfg: dict) -> str | None:
    model_name = str(cfg.get("model") or "").strip()
    if not model_name:
        return "Model path or model name is required."
    if str(cfg.get("mode", "auto")) not in {"auto", "manual"}:
        return "mode must be auto or manual."
    return None


def effective_partial_interval(cfg: dict) -> int:
    if str(cfg.get("mode", "auto")) == "manual":
        return int(cfg.get("manual_partial_interval_ms") or cfg.get("partial_interval_ms") or 900)
    return int(cfg.get("partial_interval_ms") or 900)


def should_emit_partial(state: SessionState) -> bool:
    mode = str(state.cfg.get("mode", "auto"))
    if mode == "manual":
        return bool(state.cfg.get("manual_partial_enabled"))
    return bool(state.cfg.get("auto_live_preview_enabled"))


def make_segmenter(cfg: dict) -> SpeechSegmenter:
    return SpeechSegmenter(
        sample_rate=SAMPLE_RATE,
        webrtc_sensitivity=int(cfg.get("webrtc_sensitivity", 3)),
        rms_threshold=float(cfg.get("rms_threshold", 0) or 0),
        post_speech_silence_duration=float(cfg.get("end_silence_ms", 1000)) / 1000.0,
        speech_hold_duration=float(cfg.get("speech_hold_duration", 0.5)),
        pre_recording_buffer_duration=float(cfg.get("pre_recording_buffer_duration", 0.6)),
        max_segment_seconds=float(cfg.get("max_segment_seconds", 18)),
    )


def finalize_result(raw_text: str, state: SessionState, kind: str) -> TranscriptResult | None:
    final_text = finalize_output_text(
        raw_text,
        rewrite_rules=state.rewrite_rules,
        ensure_uppercase=bool(state.cfg.get("ensure_uppercase")),
        ensure_period=bool(state.cfg.get("ensure_period")),
    )
    if not final_text:
        return None
    return TranscriptResult(raw_text=raw_text, final_text=final_text, kind=kind)


def update_history(state: SessionState, text: str):
    state.history.insert(0, text)
    state.history = trim_history(state.history, int(state.cfg.get("history_limit") or DEFAULTS["history_limit"]))


async def send_json(websocket: WebSocket, payload: dict):
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


async def transcribe_pcm(state: SessionState, pcm_bytes: bytes, kind: str) -> TranscriptResult | None:
    if not pcm_bytes or state.whisper_model is None:
        return None
    prompt_tail = state.context_prompt[-int(state.cfg["context_chars"]):] or state.cfg["initial_prompt"] or None
    raw_text = await WhisperService.transcribe_pcm_async(
        state.whisper_model,
        pcm_bytes,
        language=(state.cfg["language"] or "").strip() or None,
        task=str(state.cfg["task"] or "transcribe"),
        beam_size=int(state.cfg["beam_size"]),
        temperature=float(state.cfg["temperature"]),
        initial_prompt=prompt_tail,
        mic_gain=float(state.cfg["mic_gain"]),
    )
    if not raw_text:
        return None
    result = finalize_result(raw_text, state, kind)
    if result is None:
        return None
    if kind == "final":
        state.context_prompt = (state.context_prompt + " " + result.final_text).strip()
        update_history(state, result.final_text)
    return result


async def emit_result(websocket: WebSocket, state: SessionState, pcm_bytes: bytes, kind: str):
    result = await transcribe_pcm(state, pcm_bytes, kind)
    if result is None:
        return
    if kind == "partial":
        if result.raw_text == state.last_partial_text:
            return
        state.last_partial_text = result.raw_text
    else:
        state.last_partial_text = ""
    await send_json(
        websocket,
        {
            "type": kind,
            "text": result.final_text,
            "raw_text": result.raw_text,
        },
    )
    if kind == "final":
        await send_json(websocket, {"type": "history", "item": result.final_text})


async def start_ffmpeg():
    return await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def decoder_loop(websocket: WebSocket, state: SessionState):
    min_bytes = int(SAMPLE_RATE * 2 * (int(state.cfg["min_speech_ms"]) / 1000.0))

    while True:
        if state.ffmpeg is None or state.ffmpeg.stdout is None:
            break
        try:
            chunk = await state.ffmpeg.stdout.readexactly(FRAME_BYTES)
        except asyncio.IncompleteReadError as exc:
            chunk = exc.partial
            if not chunk:
                break

        if state.muted:
            continue

        mode = str(state.cfg.get("mode", "auto"))
        now = asyncio.get_running_loop().time()

        if mode == "manual":
            state.manual_buffer.extend(chunk)
            enough_for_partial = len(state.manual_buffer) >= min_bytes
            partial_due = (now - state.last_partial_at) * 1000.0 >= effective_partial_interval(state.cfg)
            if enough_for_partial and partial_due and should_emit_partial(state):
                state.last_partial_at = now
                tail = bytes(state.manual_buffer[-state.segmenter.max_segment_bytes :])
                try:
                    await emit_result(websocket, state, tail, "partial")
                except Exception as exc:
                    await send_json(websocket, {"type": "error", "detail": f"Partial transcription failed: {exc}"})
            continue

        finalized_segments = state.segmenter.process_chunk(chunk, mic_gain=float(state.cfg["mic_gain"]))
        enough_for_partial = state.segmenter.state.in_speech and len(state.segmenter.current_buffer()) >= min_bytes
        partial_due = (now - state.last_partial_at) * 1000.0 >= effective_partial_interval(state.cfg)
        if enough_for_partial and partial_due and should_emit_partial(state):
            state.last_partial_at = now
            tail = state.segmenter.current_buffer()[-state.segmenter.max_segment_bytes :]
            try:
                await emit_result(websocket, state, tail, "partial")
            except Exception as exc:
                await send_json(websocket, {"type": "error", "detail": f"Partial transcription failed: {exc}"})

        for pcm in finalized_segments:
            if len(pcm) >= min_bytes:
                await emit_result(websocket, state, pcm, "final")

        if state.ended and state.ffmpeg.stdout.at_eof():
            break

    if str(state.cfg.get("mode", "auto")) == "manual":
        pcm = bytes(state.manual_buffer)
        state.manual_buffer.clear()
        state.last_partial_text = ""
        if len(pcm) >= min_bytes:
            await emit_result(websocket, state, pcm, "final")
        return

    pcm = state.segmenter.flush()
    state.last_partial_text = ""
    if len(pcm) >= min_bytes:
        await emit_result(websocket, state, pcm, "final")


async def close_session(state: SessionState):
    try:
        if state.ffmpeg and state.ffmpeg.stdin:
            state.ffmpeg.stdin.close()
    except Exception:
        pass
    try:
        if state.decoder_task and not state.decoder_task.done():
            state.decoder_task.cancel()
    except Exception:
        pass
    try:
        if state.ffmpeg:
            state.ffmpeg.kill()
    except Exception:
        pass


@app.get("/api/health")
async def api_health():
    ffmpeg = ffmpeg_status()
    return {
        "ok": ffmpeg["ok"] and INDEX_FILE.exists(),
        "ffmpeg": ffmpeg,
        "index": {"ok": INDEX_FILE.exists(), "path": str(INDEX_FILE)},
        "static_dir": str(STATIC_DIR),
    }


@app.get("/api/defaults")
async def api_defaults():
    return {
        **dict(DEFAULTS),
        "available_models": list(BUILTIN_WHISPER_MODELS),
    }


@app.get("/")
async def index():
    if not INDEX_FILE.exists():
        return JSONResponse(status_code=500, content={"detail": "Missing src/rstt/web/static/index.html"})
    return FileResponse(INDEX_FILE)


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket):
    await websocket.accept()
    ffmpeg = ffmpeg_status()
    if not ffmpeg["ok"]:
        await send_json(websocket, {"type": "error", "detail": "ffmpeg is not installed or not on PATH."})
        await websocket.close()
        return

    state = SessionState()
    await send_json(
        websocket,
        {
            "type": "hello",
            "detail": "Send start, then binary audio chunks. Use mode=auto or mode=manual.",
        },
    )

    try:
        while True:
            message = await websocket.receive()

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await send_json(websocket, {"type": "error", "detail": "Invalid JSON message."})
                    continue

                msg_type = payload.get("type")

                if msg_type == "start":
                    if state.started:
                        await send_json(websocket, {"type": "error", "detail": "Session already started."})
                        continue

                    state.cfg = merge_config(payload)
                    validation_error = validate_config(state.cfg)
                    if validation_error:
                        await send_json(websocket, {"type": "error", "detail": validation_error})
                        continue

                    state.rewrite_rules = parse_rewrite_rules(str(state.cfg.get("rewrite_rules", "")))
                    state.whisper_model, resolved_compute = await WhisperService.get_model_async(
                        str(state.cfg["model"]),
                        str(state.cfg["device"]),
                        str(state.cfg["compute_type"]),
                    )
                    state.cfg["compute_type"] = resolved_compute
                    state.segmenter = make_segmenter(state.cfg)
                    state.ffmpeg = await start_ffmpeg()
                    state.started = True
                    state.ended = False
                    state.decoder_task = asyncio.create_task(decoder_loop(websocket, state))
                    await send_json(websocket, {"type": "status", "stage": "STREAMING", "cfg": state.cfg})
                    await send_json(websocket, {"type": "ack", "detail": "started"})
                    continue

                if msg_type == "mute":
                    state.muted = bool(payload.get("muted"))
                    await send_json(
                        websocket,
                        {
                            "type": "status",
                            "stage": "MUTED" if state.muted else "STREAMING",
                            "cfg": state.cfg,
                            "muted": state.muted,
                        },
                    )
                    continue

                if msg_type == "end":
                    state.ended = True
                    if state.ffmpeg and state.ffmpeg.stdin:
                        state.ffmpeg.stdin.close()
                    if state.decoder_task:
                        await state.decoder_task
                    await send_json(websocket, {"type": "done"})
                    break

                if msg_type == "ping":
                    await send_json(websocket, {"type": "pong"})
                    continue

                await send_json(websocket, {"type": "error", "detail": f"Unsupported message type: {msg_type}"})
                continue

            if message.get("bytes") is not None:
                if not state.started or state.ffmpeg is None or state.ffmpeg.stdin is None:
                    await send_json(websocket, {"type": "error", "detail": "Audio received before start."})
                    continue
                try:
                    state.ffmpeg.stdin.write(message["bytes"])
                    await state.ffmpeg.stdin.drain()
                except Exception as exc:
                    await send_json(websocket, {"type": "error", "detail": f"Failed to feed audio into ffmpeg: {exc}"})
                continue

            await send_json(websocket, {"type": "error", "detail": "Unsupported websocket frame."})
    except WebSocketDisconnect:
        pass
    except Exception:
        await send_json(websocket, {"type": "error", "detail": traceback.format_exc()})
    finally:
        await close_session(state)
