BUILTIN_WHISPER_MODELS = (
    "large-v3-turbo",
    "large-v3",
)

APP_DEFAULTS = {
    "mode": "auto",
    "model": BUILTIN_WHISPER_MODELS[1],
    "device": "cuda",
    "compute_type": "auto",
    "language": "yue",
    "task": "transcribe",
    "beam_size": 2,
    "temperature": 0.1,
    "initial_prompt": "以下係廣東話口語逐字稿：",
    "rewrite_rules": "",
    "mic_gain": 1.8,
    "webrtc_sensitivity": 3,
    "rms_threshold": 650,
    "post_speech_silence_duration": 1.0,
    "end_silence_ms": 1000,
    "min_length_of_recording": 1,
    "min_speech_ms": 1000,
    "pre_recording_buffer_duration": 0.6,
    "speech_hold_duration": 0.5,
    "partial_interval_ms": 900,
    "manual_partial_interval_ms": 900,
    "max_segment_seconds": 18,
    "context_chars": 220,
    "manual_partial_enabled": False,
    "auto_live_preview_enabled": False,
    "ensure_uppercase": False,
    "ensure_period": False,
    "history_limit": 200,
}

DESKTOP_DEFAULT_OVERRIDES = {
    "auto_live_preview_enabled": False,
}

WEB_DEFAULT_OVERRIDES = {
    "task": "transcribe",
    "auto_live_preview_enabled": True,
    "end_silence_ms": 1200,
    "max_segment_seconds": 24,
}


def merged_defaults(*overrides: dict) -> dict:
    result = dict(APP_DEFAULTS)
    for override in overrides:
        if override:
            result.update(override)
    return result
