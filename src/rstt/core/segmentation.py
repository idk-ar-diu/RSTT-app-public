from collections import deque
from dataclasses import dataclass, field

from .audio import SAMPLE_RATE, pcm_rms, sensitivity_to_rms_threshold


@dataclass(slots=True)
class SegmenterState:
    in_speech: bool = False
    silence_ms: int = 0
    speech_ms: int = 0
    voice_ms: int = 0
    speech_hold_remaining_ms: int = 0
    speech_buffer: bytearray = field(default_factory=bytearray)
    pre_buffer: deque[bytes] = field(default_factory=deque)
    pre_buffer_bytes: int = 0


class SpeechSegmenter:
    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        webrtc_sensitivity: int = 3,
        rms_threshold: float | None = None,
        post_speech_silence_duration: float = 1.0,
        speech_hold_duration: float = 0.5,
        pre_recording_buffer_duration: float = 0.6,
        max_segment_seconds: float = 12.0,
        keep_alive_ratio: float = 0.8,
        start_speech_duration: float = 0.12,
    ):
        self.sample_rate = sample_rate
        resolved_rms = float(rms_threshold) if rms_threshold is not None else 0.0
        if resolved_rms > 0:
            self.rms_threshold = resolved_rms
        else:
            self.rms_threshold = float(sensitivity_to_rms_threshold(webrtc_sensitivity))
        self.keep_alive_threshold = max(120.0, self.rms_threshold * keep_alive_ratio)
        self.silence_ms_limit = max(800, int(float(post_speech_silence_duration) * 1000.0))
        self.speech_hold_ms = max(250, int(float(speech_hold_duration) * 1000.0))
        self.start_speech_ms = max(60, int(float(start_speech_duration) * 1000.0))
        self.pre_buffer_limit = int(self.sample_rate * 2 * max(0.1, float(pre_recording_buffer_duration)))
        self.max_segment_bytes = int(self.sample_rate * 2 * max(1.0, float(max_segment_seconds)))
        self.hard_max_segment_bytes = int(self.max_segment_bytes * 2.5)
        self.state = SegmenterState()

    def _append_pre_buffer(self, chunk: bytes):
        self.state.pre_buffer.append(chunk)
        self.state.pre_buffer_bytes += len(chunk)
        while self.state.pre_buffer_bytes > self.pre_buffer_limit and self.state.pre_buffer:
            removed = self.state.pre_buffer.popleft()
            self.state.pre_buffer_bytes -= len(removed)

    def process_chunk(self, chunk: bytes, *, mic_gain: float = 1.0) -> list[bytes]:
        if not chunk:
            return []

        rms = pcm_rms(chunk, mic_gain)
        frame_ms = int((len(chunk) / 2 / self.sample_rate) * 1000)
        is_voice = rms >= (self.keep_alive_threshold if self.state.in_speech else self.rms_threshold)
        finalized = []

        if not self.state.in_speech:
            self._append_pre_buffer(chunk)

        if is_voice:
            started_now = False
            if not self.state.in_speech:
                self.state.voice_ms += frame_ms
                if self.state.voice_ms >= self.start_speech_ms:
                    self.state.in_speech = True
                    self.state.silence_ms = 0
                    self.state.speech_ms = 0
                    self.state.speech_hold_remaining_ms = self.speech_hold_ms
                    self.state.speech_buffer = bytearray(b"".join(self.state.pre_buffer))
                    started_now = True
            else:
                self.state.voice_ms = 0
            if self.state.in_speech and not started_now:
                self.state.speech_buffer.extend(chunk)
                self.state.speech_ms += frame_ms
            if self.state.in_speech:
                if started_now:
                    self.state.speech_ms = int((len(self.state.speech_buffer) / 2 / self.sample_rate) * 1000)
                self.state.silence_ms = 0
                self.state.speech_hold_remaining_ms = self.speech_hold_ms
        elif self.state.in_speech:
            self.state.voice_ms = 0
            self.state.speech_buffer.extend(chunk)
            self.state.speech_ms += frame_ms
            if self.state.speech_hold_remaining_ms > 0:
                self.state.speech_hold_remaining_ms = max(0, self.state.speech_hold_remaining_ms - frame_ms)
            else:
                self.state.silence_ms += frame_ms
        else:
            self.state.voice_ms = 0

        effective_silence_limit = self._effective_silence_limit()
        should_finalize = self.state.in_speech and (
            self.state.silence_ms >= effective_silence_limit
            or len(self.state.speech_buffer) >= self.hard_max_segment_bytes
        )
        if should_finalize:
            finalized.append(bytes(self.state.speech_buffer))
            self.reset_after_finalize()

        return finalized

    def current_buffer(self) -> bytes:
        return bytes(self.state.speech_buffer)

    def flush(self) -> bytes:
        pcm = bytes(self.state.speech_buffer)
        self.reset_after_finalize()
        return pcm

    def _effective_silence_limit(self) -> int:
        if not self.state.in_speech:
            return self.silence_ms_limit

        # Longer utterances need a slightly longer trailing pause to avoid
        # splitting the sentence at natural mid-phrase hesitations.
        extra_ms = max(0, self.state.speech_ms - 2500) // 1000 * 120
        return self.silence_ms_limit + min(1200, extra_ms)

    def reset_after_finalize(self):
        self.state.in_speech = False
        self.state.silence_ms = 0
        self.state.speech_ms = 0
        self.state.voice_ms = 0
        self.state.speech_hold_remaining_ms = 0
        self.state.speech_buffer.clear()
        self.state.pre_buffer.clear()
        self.state.pre_buffer_bytes = 0
