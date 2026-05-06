import asyncio
import threading

from faster_whisper import WhisperModel

from .models import TimedTranscriptSegment
from .audio import normalize_audio_bytes

_MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}
_MODEL_LOCK = threading.Lock()
_ASYNC_MODEL_LOCK = asyncio.Lock()


def is_unsupported_compute_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "compute type" in text
        and ("float16" in text or "int8_float16" in text)
        and ("do not support" in text or "not support efficient" in text)
    )


def build_compute_fallbacks(device: str, preferred: str) -> list[str]:
    device = (device or "").strip().lower()
    preferred = (preferred or "default").strip().lower()

    if preferred == "auto":
        preferred = "float16" if device != "cpu" else "int8"

    if device == "cpu":
        candidates = [preferred, "int8", "default"]
    else:
        candidates = [preferred, "int8_float16", "int8", "default"]

    seen = set()
    ordered = []
    for item in candidates:
        if item and item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


class WhisperService:
    @staticmethod
    def get_model(model_name: str, device: str, compute_type: str) -> tuple[WhisperModel, str]:
        candidates = build_compute_fallbacks(device, compute_type)
        last_exc = None

        with _MODEL_LOCK:
            for candidate in candidates:
                cache_key = (model_name, device, candidate)
                if cache_key in _MODEL_CACHE:
                    return _MODEL_CACHE[cache_key], candidate

            for candidate in candidates:
                try:
                    model = WhisperModel(model_name, device=device, compute_type=candidate)
                    _MODEL_CACHE[(model_name, device, candidate)] = model
                    return model, candidate
                except Exception as exc:
                    last_exc = exc
                    if is_unsupported_compute_error(exc) and candidate != candidates[-1]:
                        continue
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unable to load whisper model.")

    @staticmethod
    async def get_model_async(model_name: str, device: str, compute_type: str) -> tuple[WhisperModel, str]:
        async with _ASYNC_MODEL_LOCK:
            return await asyncio.to_thread(WhisperService.get_model, model_name, device, compute_type)

    @staticmethod
    def transcribe_pcm(
        model: WhisperModel,
        pcm_bytes: bytes,
        *,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        mic_gain: float,
        task: str = "transcribe",
        temperature: float = 0.2,
    ) -> str:
        audio = normalize_audio_bytes(pcm_bytes, mic_gain)
        if audio.size == 0:
            return ""
        segments, _ = model.transcribe(
            audio,
            language=language or None,
            task=task,
            vad_filter=False,
            beam_size=max(1, int(beam_size)),
            temperature=float(temperature),
            initial_prompt=initial_prompt or None,
            condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments).strip()

    @staticmethod
    def transcribe_pcm_segments(
        model: WhisperModel,
        pcm_bytes: bytes,
        *,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        mic_gain: float,
        task: str = "transcribe",
        temperature: float = 0.2,
    ) -> list[TimedTranscriptSegment]:
        audio = normalize_audio_bytes(pcm_bytes, mic_gain)
        if audio.size == 0:
            return []
        segments, _ = model.transcribe(
            audio,
            language=language or None,
            task=task,
            vad_filter=False,
            beam_size=max(1, int(beam_size)),
            temperature=float(temperature),
            initial_prompt=initial_prompt or None,
            condition_on_previous_text=False,
        )
        return [
            TimedTranscriptSegment(
                start=float(segment.start or 0.0),
                end=float(segment.end or 0.0),
                raw_text=(segment.text or "").strip(),
                final_text=(segment.text or "").strip(),
            )
            for segment in segments
            if (segment.text or "").strip()
        ]

    @staticmethod
    def transcribe_pcm_segments_iter(
        model: WhisperModel,
        pcm_bytes: bytes,
        *,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        mic_gain: float,
        task: str = "transcribe",
        temperature: float = 0.2,
    ):
        audio = normalize_audio_bytes(pcm_bytes, mic_gain)
        if audio.size == 0:
            return
        segments, _ = model.transcribe(
            audio,
            language=language or None,
            task=task,
            vad_filter=False,
            beam_size=max(1, int(beam_size)),
            temperature=float(temperature),
            initial_prompt=initial_prompt or None,
            condition_on_previous_text=False,
        )
        for segment in segments:
            text = (segment.text or "").strip()
            if not text:
                continue
            yield TimedTranscriptSegment(
                start=float(segment.start or 0.0),
                end=float(segment.end or 0.0),
                raw_text=text,
                final_text=text,
            )

    @staticmethod
    async def transcribe_pcm_async(
        model: WhisperModel,
        pcm_bytes: bytes,
        *,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        mic_gain: float,
        task: str = "transcribe",
        temperature: float = 0.2,
    ) -> str:
        return await asyncio.to_thread(
            WhisperService.transcribe_pcm,
            model,
            pcm_bytes,
            language=language,
            beam_size=beam_size,
            initial_prompt=initial_prompt,
            mic_gain=mic_gain,
            task=task,
            temperature=temperature,
        )

    @staticmethod
    async def transcribe_pcm_segments_async(
        model: WhisperModel,
        pcm_bytes: bytes,
        *,
        language: str | None,
        beam_size: int,
        initial_prompt: str | None,
        mic_gain: float,
        task: str = "transcribe",
        temperature: float = 0.2,
    ) -> list[TimedTranscriptSegment]:
        return await asyncio.to_thread(
            WhisperService.transcribe_pcm_segments,
            model,
            pcm_bytes,
            language=language,
            beam_size=beam_size,
            initial_prompt=initial_prompt,
            mic_gain=mic_gain,
            task=task,
            temperature=temperature,
        )
