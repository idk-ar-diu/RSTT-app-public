import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
MANUAL_PARTIAL_MIN_SECONDS = 0.8
MANUAL_PARTIAL_TAIL_SECONDS = 8.0


def normalize_audio_bytes(raw_pcm: bytes, mic_gain: float) -> np.ndarray:
    audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32)
    if audio.size == 0:
        return np.array([], dtype=np.float32)
    audio = audio / 32768.0
    return np.clip(audio * float(mic_gain), -1.0, 1.0)


def pcm_bytes_to_float_array(pcm_bytes: bytes, mic_gain: float) -> np.ndarray:
    return normalize_audio_bytes(pcm_bytes, mic_gain)


def pcm_rms(pcm_bytes: bytes, mic_gain: float = 1.0) -> float:
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))) * float(mic_gain))


def sensitivity_to_rms_threshold(level: int) -> int:
    mapping = {
        0: 1200,
        1: 900,
        2: 650,
        3: 450,
    }
    return mapping.get(int(level), 650)


def is_expected_stop_exception(exc: Exception) -> bool:
    text = str(exc or "").lower()
    exc_name = exc.__class__.__name__.lower()
    return (
        "callbackstop" in exc_name
        or (
            isinstance(exc, sd.PortAudioError)
            and any(
                token in text
                for token in (
                    "callback",
                    "abort",
                    "aborted",
                    "stopped",
                    "stream closed",
                    "device unavailable",
                )
            )
        )
    )
