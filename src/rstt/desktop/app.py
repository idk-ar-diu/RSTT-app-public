import json
import os
import queue
import sys
import time
import traceback
from pathlib import Path

if sys.platform.startswith("win"):
    os.environ.setdefault("QT_QPA_PLATFORM", "windows:dpiawareness=1")

import numpy as np
import pyautogui
import pyperclip
import sounddevice as sd
from faster_whisper import WhisperModel
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QFileDialog,
    QFormLayout,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from rstt.core.audio import (
    MANUAL_PARTIAL_MIN_SECONDS,
    MANUAL_PARTIAL_TAIL_SECONDS,
    SAMPLE_RATE,
    is_expected_stop_exception,
    normalize_audio_bytes,
    pcm_rms,
)
from rstt.core.config import BUILTIN_WHISPER_MODELS, DESKTOP_DEFAULT_OVERRIDES, merged_defaults
from rstt.core.segmentation import SpeechSegmenter
from rstt.core.text import finalize_output_text, parse_rewrite_rules
from rstt.core.whisper import WhisperService

SETTINGS_FILE = Path.home() / ".realtimestt_gui_settings.json"
MANUAL_PARTIAL_PREFIX = "[partial] "
SYSTEM_LOG_ENTRY_LIMIT = 10
NOISE_CALIBRATION_QUIET_SECONDS = 1.5
NOISE_CALIBRATION_SPEECH_SECONDS = 2.0


def paste_hotkey():
    return ("command", "v") if sys.platform == "darwin" else ("ctrl", "v")


def normalize_model_setting(model_value: str, default_model: str) -> tuple[str, bool]:
    text = str(model_value or "").strip()
    if not text:
        return default_model, bool(default_model)

    normalized = text.replace("\\", "/").strip()
    lowered = normalized.lower()

    alias_map = {
        "openai/whisper-large-v3-turbo": "large-v3-turbo",
        "openai/whisper-large-v3": "large-v3",
    }
    if lowered in alias_map:
        replacement = alias_map[lowered]
        return replacement, replacement != text

    if (
        "ylpeter/faster-whisper-large-v3-turbo-cantonese-16" in lowered
        or "models--ylpeter--faster-whisper-large-v3-turbo-cantonese-16" in lowered
    ):
        return "large-v3-turbo", True

    return text, False


class RecorderThread(QThread):
    new_text = Signal(str)
    engine_changed = Signal(bool)
    stage_changed = Signal(str)
    error = Signal(str)
    log = Signal(str)

    def __init__(
        self,
        model: str,
        device: str,
        config: dict,
        start_muted: bool = False,
        input_device_index: int | None = None,
    ):
        super().__init__()
        self.model = model
        self.device = device
        self.config = dict(config or {})
        self._muted = bool(start_muted)
        self._last_stage = None
        self._stop_reason = "thread ended naturally"
        self._stop_requested = False
        self._audio_queue = queue.Queue()
        self.input_device_index = input_device_index

    def set_muted(self, muted: bool):
        self._muted = bool(muted)

    def _set_stage(self, stage: str):
        if stage != self._last_stage:
            self._last_stage = stage
            self.stage_changed.emit(stage)

    def _transcribe_audio(self, model: WhisperModel, pcm_bytes: bytes, beam_size: int, prompt: str | None) -> str:
        return WhisperService.transcribe_pcm(
            model,
            pcm_bytes,
            language=self.config.get("language") or None,
            beam_size=beam_size,
            initial_prompt=prompt,
            mic_gain=float(self.config.get("mic_gain", 1.0)),
            temperature=float(self.config.get("temperature", 0.1)),
        )

    def run(self):
        self.engine_changed.emit(True)
        self.log.emit("[INFO] Auto recorder thread started")
        stream = None
        model = None
        try:
            requested_compute = str(self.config.get("compute_type", "default"))
            model, resolved_compute = WhisperService.get_model(self.model, self.device, requested_compute)
            if resolved_compute != requested_compute:
                self.log.emit(
                    "[WARN] Auto mode fell back "
                    f"from compute_type={requested_compute} to {resolved_compute}."
                )

            beam_size = int(self.config.get("beam_size", 1))
            prompt = self.config.get("initial_prompt") or None
            mic_gain = float(self.config.get("mic_gain", 1.0))
            segmenter = SpeechSegmenter(
                sample_rate=SAMPLE_RATE,
                webrtc_sensitivity=int(self.config.get("webrtc_sensitivity", 3)),
                rms_threshold=float(self.config.get("rms_threshold", 0) or 0),
                post_speech_silence_duration=float(self.config.get("post_speech_silence_duration", 1.0)),
                speech_hold_duration=float(self.config.get("speech_hold_duration", 0.5)),
                pre_recording_buffer_duration=float(self.config.get("pre_recording_buffer_duration", 0.6)),
                max_segment_seconds=float(self.config.get("max_segment_seconds", 12.0)),
            )

            def callback(indata, frames, callback_time, status):
                if status:
                    self.log.emit(f"[WARN] Audio input status: {status}")
                if self._stop_requested:
                    raise sd.CallbackStop()
                self._audio_queue.put(bytes(indata))

            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                dtype="int16",
                channels=1,
                device=self.input_device_index,
                callback=callback,
            )
            stream.start()
            self._set_stage("MUTED" if self._muted else "LISTENING")

            while not self._stop_requested:
                if self._muted:
                    self._set_stage("MUTED")
                    try:
                        self._audio_queue.get(timeout=0.05)
                    except queue.Empty:
                        pass
                    continue

                try:
                    chunk = self._audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                if not chunk:
                    continue

                finalized_segments = segmenter.process_chunk(chunk, mic_gain=mic_gain)
                if finalized_segments:
                    self._set_stage("PROCESSING")
                elif segmenter.state.in_speech:
                    self._set_stage("RECORDING")
                else:
                    self._set_stage("LISTENING")

                for pcm_bytes in finalized_segments:
                    try:
                        final_text = self._transcribe_audio(model, pcm_bytes, beam_size, prompt)
                        if final_text:
                            self.new_text.emit(final_text)
                    except Exception as exc:
                        self.log.emit(f"[WARN] Auto final transcription failed: {exc}")
                    self._set_stage("LISTENING")

            remaining_pcm = segmenter.flush()
            if remaining_pcm:
                self._set_stage("PROCESSING")
                final_text = self._transcribe_audio(model, remaining_pcm, beam_size, prompt)
                if final_text:
                    self.new_text.emit(final_text)
        except Exception as exc:
            if self._stop_requested and is_expected_stop_exception(exc):
                self.log.emit(f"[INFO] Auto recorder stopped cleanly ({exc})")
            elif self._stop_requested:
                self.log.emit(f"[INFO] Auto recorder stopped while shutting down ({exc})")
            else:
                self.error.emit(traceback.format_exc())
        finally:
            try:
                if stream is not None:
                    stream.stop()
                    stream.close()
            except Exception:
                self.log.emit("[WARN] Auto audio stream cleanup failed.")
            self.log.emit(f"[INFO] Auto recorder thread finishing ({self._stop_reason})")
            self._set_stage("STOPPED")
            self.engine_changed.emit(False)

    def stop(self, reason: str = "stop requested"):
        self._stop_reason = reason
        self.log.emit(f"[INFO] Stop requested ({reason})")
        self._stop_requested = True


class ManualRecorderThread(QThread):
    partial_text = Signal(str)
    final_text = Signal(str)
    engine_changed = Signal(bool)
    stage_changed = Signal(str)
    error = Signal(str)
    log = Signal(str)

    def __init__(
        self,
        model: str,
        device: str,
        compute_type: str,
        language: str,
        beam_size: int,
        temperature: float,
        initial_prompt: str | None,
        mic_gain: float,
        partial_enabled: bool,
        partial_interval_ms: int,
        input_device_index: int | None = None,
    ):
        super().__init__()
        self.model = model
        self.device = device
        self.compute_type = compute_type
        self.language = language or None
        self.beam_size = int(beam_size)
        self.temperature = float(temperature)
        self.initial_prompt = initial_prompt or None
        self.mic_gain = float(mic_gain)
        self.partial_enabled = bool(partial_enabled)
        self.partial_interval_ms = int(partial_interval_ms)
        self._stop_requested = False
        self._raw_chunks = []
        self._last_partial_text = ""
        self.input_device_index = input_device_index

    def stop(self):
        self._stop_requested = True

    def _transcribe_audio(self, model: WhisperModel, pcm_bytes: bytes) -> str:
        return WhisperService.transcribe_pcm(
            model,
            pcm_bytes,
            language=self.language,
            beam_size=self.beam_size,
            initial_prompt=self.initial_prompt,
            mic_gain=self.mic_gain,
            temperature=self.temperature,
        )

    def _emit_partial(self, model: WhisperModel):
        if not self.partial_enabled:
            return
        raw_pcm = b"".join(self._raw_chunks)
        if len(raw_pcm) < int(SAMPLE_RATE * 2 * MANUAL_PARTIAL_MIN_SECONDS):
            return
        tail_bytes = int(SAMPLE_RATE * 2 * MANUAL_PARTIAL_TAIL_SECONDS)
        text = self._transcribe_audio(model, raw_pcm[-tail_bytes:])
        if text and text != self._last_partial_text:
            self._last_partial_text = text
            self.partial_text.emit(text)

    def run(self):
        self.engine_changed.emit(True)
        self.stage_changed.emit("MANUAL_RECORDING")
        self.log.emit("[INFO] Manual recorder thread started")
        model = None
        stream = None
        try:
            requested_compute = self.compute_type
            model, resolved_compute = WhisperService.get_model(self.model, self.device, requested_compute)
            if resolved_compute != requested_compute:
                self.log.emit(
                    "[WARN] Manual mode fell back "
                    f"from compute_type={requested_compute} to {resolved_compute}."
                )
            self.compute_type = resolved_compute

            def callback(indata, frames, callback_time, status):
                if status:
                    self.log.emit(f"[WARN] Audio input status: {status}")
                if self._stop_requested:
                    raise sd.CallbackStop()
                self._raw_chunks.append(bytes(indata))

            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                dtype="int16",
                channels=1,
                device=self.input_device_index,
                callback=callback,
            )
            stream.start()
            next_partial_at = time.monotonic() + (self.partial_interval_ms / 1000.0)
            while not self._stop_requested:
                self.msleep(50)
                now = time.monotonic()
                if self.partial_enabled and now >= next_partial_at:
                    next_partial_at = now + (self.partial_interval_ms / 1000.0)
                    try:
                        self._emit_partial(model)
                    except Exception as exc:
                        self.log.emit(f"[WARN] Manual partial transcription failed: {exc}")

            if stream:
                stream.stop()
                stream.close()
                stream = None

            self.stage_changed.emit("MANUAL_PROCESSING")
            raw_pcm = b"".join(self._raw_chunks)
            if not raw_pcm:
                self.log.emit("[INFO] Manual recording produced no audio.")
                return
            text = self._transcribe_audio(model, raw_pcm)
            if text:
                self.final_text.emit(text)
            else:
                self.log.emit("[INFO] Manual transcription produced empty text.")
        except sd.PortAudioError as exc:
            if self._stop_requested and is_expected_stop_exception(exc):
                self.log.emit(f"[INFO] Manual recorder stopped cleanly ({exc})")
            elif self._stop_requested:
                self.log.emit(f"[INFO] Manual recorder stopped while shutting down ({exc})")
            else:
                self.error.emit(f"Microphone error:\n{exc}")
        except Exception as exc:
            if self._stop_requested and is_expected_stop_exception(exc):
                self.log.emit(f"[INFO] Manual recorder stopped cleanly ({exc})")
            elif self._stop_requested:
                self.log.emit(f"[INFO] Manual recorder stopped while shutting down ({exc})")
            else:
                self.error.emit(traceback.format_exc())
        finally:
            try:
                if stream is not None:
                    stream.stop()
                    stream.close()
            except Exception:
                self.log.emit("[WARN] Manual audio stream cleanup failed.")
            self.stage_changed.emit("STOPPED")
            self.engine_changed.emit(False)
            self.log.emit("[INFO] Manual recorder thread finished")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RealtimeSTT GUI (Low Latency + Manual Rec)")
        self.setMinimumSize(860, 660)
        self.resize(900, 1200)
        self.setObjectName("MainWindow")
        font = QFont("Segoe UI")
        font.setFamilies(["Segoe UI", "Microsoft JhengHei UI", "Microsoft YaHei UI", "Arial"])
        font.setPointSizeF(10.0)
        self.setFont(font)

        pyautogui.FAILSAFE = False

        self.auto_thread = None
        self.manual_thread = None
        self.last_text = ""
        self._manual_text_buffer = ""
        self._pending_history_text = ""
        self.last_pasted_text = ""
        self._rewrite_rules = []
        self._manual_partial_interval_ms = 900
        self._manual_partial_enabled = False
        self._auto_live_preview_enabled = False
        self._preferred_input_device_index = None
        self._log_entries = []

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.save_user_settings)

        self.led_engine = QLabel()
        self.led_engine.setFixedSize(18, 18)
        self.led_engine.setObjectName("StatusLed")
        self.led_stage = QLabel()
        self.led_stage.setFixedSize(18, 18)
        self.led_stage.setObjectName("StatusLed")
        self.lbl_stage = QLabel("Stopped")
        self.lbl_stage.setObjectName("StageLabel")
        self._set_engine_led(False)
        self._set_stage_ui("STOPPED")

        self.model_path = QLineEdit()
        self.model_path.setObjectName("ModelPathInput")
        self.model_path.setPlaceholderText("Enter a local faster-whisper folder or model name")
        self.model_path.textChanged.connect(self._update_action_buttons)

        self.btn_browse = QPushButton("Browse")
        self.btn_browse.setObjectName("GhostButton")
        self.btn_browse.setMinimumHeight(44)
        self.btn_browse.clicked.connect(self.browse_model)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["cuda", "cpu"])

        self.input_device_combo = QComboBox()
        self.btn_refresh_input = QPushButton("Refresh Mics")
        self.btn_refresh_input.setObjectName("GhostButton")
        self.btn_refresh_input.setMinimumHeight(36)
        self.btn_refresh_input.clicked.connect(self.reload_input_devices)

        self.compute_type_combo = QComboBox()
        self.compute_type_combo.addItems(["auto", "default", "float16", "int8", "int8_float16"])

        self.language_edit = QLineEdit()
        self.language_edit.setPlaceholderText("Language code, for example yue")

        self.beam_size = QSpinBox()
        self.beam_size.setRange(1, 30)

        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 1.0)
        self.temperature.setSingleStep(0.05)
        self.temperature.setDecimals(2)

        self.use_silero = QCheckBox("Silero end-of-speech")
        self.use_silero.setChecked(True)

        self.webrtc_sensitivity = QSpinBox()
        self.webrtc_sensitivity.setRange(0, 3)

        self.rms_threshold = QSpinBox()
        self.rms_threshold.setRange(100, 5000)
        self.rms_threshold.setSingleStep(50)
        self.rms_threshold.setToolTip("Higher values reject more background noise before auto recording starts.")

        self.silence_sec = QDoubleSpinBox()
        self.silence_sec.setRange(0.1, 10.0)
        self.silence_sec.setSingleStep(0.1)

        self.min_recording = QDoubleSpinBox()
        self.min_recording.setRange(0.1, 30.0)
        self.min_recording.setSingleStep(0.1)

        self.mic_gain = QDoubleSpinBox()
        self.mic_gain.setRange(1.0, 4.0)
        self.mic_gain.setSingleStep(0.1)
        self.mic_gain.setSuffix("x")
        self.mic_gain.setToolTip("Mic Gain applies to both auto and manual modes.")

        self.prompt_box = QPlainTextEdit()
        self.prompt_box.setFixedHeight(96)
        self.prompt_box.setPlaceholderText(
            "Optional initial prompt.\nUseful for names, jargon, or language hints.\n"
            "This is passed to both auto and manual transcription."
        )

        self.rules_box = QPlainTextEdit()
        self.rules_box.setFixedHeight(96)
        self.rules_box.setPlaceholderText(
            "Live rewrite rules.\nOne rule per line using A->B or A=B.\n"
            "Lines starting with # are ignored."
        )
        self.rules_box.textChanged.connect(self.on_rules_changed)

        self.ensure_uppercase = QCheckBox("Sentence starts uppercase")
        self.ensure_period = QCheckBox("Sentence ends with period")
        self.history_limit = QSpinBox()
        self.history_limit.setRange(10, 5000)

        self.current_text = QPlainTextEdit()
        self.current_text.setObjectName("TranscriptBox")
        self.current_text.setReadOnly(True)
        self.current_text.setPlaceholderText("Current transcription will appear here.")
        self.current_text.setMinimumHeight(150)

        self.btn_copy_now = QPushButton("Copy Now")
        self.btn_copy_now.setObjectName("GhostButton")
        self.btn_copy_now.setMinimumHeight(44)
        self.btn_copy_now.clicked.connect(self.copy_current_text)

        self.btn_history_mode = QPushButton()
        self.btn_history_mode.setObjectName("ToggleButton")
        self.btn_history_mode.setCheckable(True)
        self.btn_history_mode.setMinimumHeight(40)
        self.btn_history_mode.toggled.connect(self.on_history_mode_toggled)
        self._refresh_history_mode_button()

        self.btn_toggle = QPushButton("Start")
        self.btn_toggle.setObjectName("PrimaryButton")
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setMinimumHeight(48)
        self.btn_toggle.toggled.connect(self.on_toggle)

        self.btn_manual = QPushButton("Manual Rec")
        self.btn_manual.setObjectName("SecondaryButton")
        self.btn_manual.setCheckable(True)
        self.btn_manual.setMinimumHeight(48)
        self.btn_manual.toggled.connect(self.on_manual_toggle)

        self.btn_mute = QPushButton("Mute Mic")
        self.btn_mute.setObjectName("WarningButton")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setMinimumHeight(48)
        self.btn_mute.toggled.connect(self.on_mute_toggled)

        self.btn_auto_copy = QPushButton("Auto-Copy")
        self.btn_auto_copy.setObjectName("ToggleButton")
        self.btn_auto_copy.setCheckable(True)
        self.btn_auto_copy.setMinimumHeight(48)

        self.btn_auto_paste = QPushButton("Auto-Paste")
        self.btn_auto_paste.setObjectName("ToggleButton")
        self.btn_auto_paste.setCheckable(True)
        self.btn_auto_paste.setMinimumHeight(48)

        self.btn_clear = QPushButton("Clear History")
        self.btn_clear.setObjectName("GhostButton")
        self.btn_clear.setMinimumHeight(44)
        self.btn_clear.clicked.connect(self.clear_history)

        self.summary_model_btn = QPushButton()
        self.summary_model_btn.setObjectName("SummaryButton")
        self.summary_model_btn.setMinimumHeight(84)
        self.summary_model_btn.clicked.connect(self.edit_model_settings)

        self.summary_mic_btn = QPushButton()
        self.summary_mic_btn.setObjectName("SummaryButton")
        self.summary_mic_btn.setMinimumHeight(84)
        self.summary_mic_btn.clicked.connect(self.edit_audio_settings)

        self.summary_runtime_btn = QPushButton()
        self.summary_runtime_btn.setObjectName("SummaryButton")
        self.summary_runtime_btn.setMinimumHeight(84)
        self.summary_runtime_btn.clicked.connect(self.edit_runtime_settings)

        self.summary_normalize_btn = QPushButton()
        self.summary_normalize_btn.setObjectName("SummaryButton")
        self.summary_normalize_btn.setMinimumHeight(84)
        self.summary_normalize_btn.clicked.connect(self.edit_normalize_settings)

        self.summary_prompt_btn = QPushButton()
        self.summary_prompt_btn.setObjectName("SummaryButton")
        self.summary_prompt_btn.setMinimumHeight(84)
        self.summary_prompt_btn.clicked.connect(self.edit_prompt_settings)

        self.summary_rules_btn = QPushButton()
        self.summary_rules_btn.setObjectName("SummaryButton")
        self.summary_rules_btn.setMinimumHeight(84)
        self.summary_rules_btn.clicked.connect(self.edit_rules_settings)

        self.history_list = QListWidget()
        self.history_list.setObjectName("HistoryList")
        self.history_list.itemDoubleClicked.connect(self.on_history_click)

        self.log = QPlainTextEdit()
        self.log.setObjectName("LogBox")
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(150)
        self.log.setPlaceholderText("Log / Errors")

        container = QWidget()
        container.setObjectName("CentralWidget")
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(14)

        hero_panel = QFrame()
        hero_panel.setObjectName("HeroPanel")
        hero_layout = QVBoxLayout(hero_panel)
        hero_layout.setContentsMargins(16, 12, 16, 12)
        hero_layout.setSpacing(8)

        hero_copy = QHBoxLayout()
        hero_copy.setSpacing(10)
        eyebrow = QLabel("REALTIME TRANSCRIPTION CONSOLE")
        eyebrow.setObjectName("EyebrowLabel")
        hero_title = QLabel("RSTT APP")
        hero_title.setObjectName("HeroTitle")
        hero_subtitle = QLabel("Desktop live transcription")
        hero_subtitle.setObjectName("HeroSubtitle")
        hero_copy.addWidget(eyebrow)
        hero_copy.addWidget(hero_title)
        hero_copy.addWidget(hero_subtitle)
        hero_copy.addStretch(1)
        hero_layout.addLayout(hero_copy)

        status_shell = QFrame()
        status_shell.setObjectName("StatusShell")
        status_layout = QVBoxLayout(status_shell)
        status_layout.setContentsMargins(14, 12, 14, 12)
        status_layout.setSpacing(12)

        engine_row = QHBoxLayout()
        engine_row.setSpacing(8)
        engine_label = QLabel("Engine")
        engine_label.setObjectName("InfoLabel")
        engine_row.addWidget(engine_label)
        engine_row.addWidget(self.led_engine)
        engine_state = QLabel("Recorder Core")
        engine_state.setObjectName("InfoValue")
        engine_row.addWidget(engine_state)
        status_layout.addLayout(engine_row)

        stage_row = QHBoxLayout()
        stage_row.setSpacing(8)
        stage_label = QLabel("Stage")
        stage_label.setObjectName("InfoLabel")
        stage_row.addWidget(stage_label)
        stage_row.addWidget(self.led_stage)
        stage_row.addWidget(self.lbl_stage)
        stage_row.addStretch(1)
        status_layout.addLayout(stage_row)

        status_panel, status_body = self._make_panel(
            "System Status",
            "Recorder core state and current stage at a glance.",
        )
        status_body.addWidget(status_shell)

        control_panel, control_body = self._make_panel(
            "System Configuration",
            "Tap any item to edit in a popup window.",
        )
        self.btn_reset_defaults = QPushButton("Reset to Defaults")
        self.btn_reset_defaults.setObjectName("GhostButton")
        self.btn_reset_defaults.setMinimumHeight(36)
        self.btn_reset_defaults.clicked.connect(self.reset_to_defaults)
        config_grid = QGridLayout()
        config_grid.setHorizontalSpacing(10)
        config_grid.setVerticalSpacing(10)
        config_grid.addWidget(self.summary_model_btn, 0, 0)
        config_grid.addWidget(self.summary_mic_btn, 0, 1)
        config_grid.addWidget(self.summary_runtime_btn, 1, 0)
        config_grid.addWidget(self.summary_normalize_btn, 1, 1)
        config_grid.setColumnStretch(0, 1)
        config_grid.setColumnStretch(1, 1)
        control_body.addWidget(self.btn_reset_defaults, 0, Qt.AlignmentFlag.AlignRight)
        control_body.addLayout(config_grid)

        text_panel, text_body = self._make_panel(
            "Prompt and Rewrite Logic",
            "Popup editing only. Main screen stays compact.",
        )
        text_body.addWidget(self.summary_prompt_btn)
        text_body.addWidget(self.summary_rules_btn)

        main_layout.addWidget(hero_panel)
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        top_row.addWidget(status_panel, 3)
        top_row.addWidget(control_panel, 5)
        main_layout.addLayout(top_row)
        main_layout.addWidget(text_panel)

        transcript_panel, transcript_body = self._make_panel(
            "Live Transcript",
            "Current transcription stream with direct clipboard actions and recorder controls.",
        )
        current_row = QHBoxLayout()
        current_row.addWidget(self.current_text, 1)
        side_actions = QVBoxLayout()
        side_actions.setSpacing(10)
        side_actions.addWidget(self.btn_copy_now)
        side_actions.addWidget(self.btn_history_mode)
        side_actions.addStretch(1)
        current_row.addLayout(side_actions, 0)
        transcript_body.addLayout(current_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(12)
        action_row.addWidget(self.btn_toggle)
        action_row.addWidget(self.btn_manual)
        action_row.addWidget(self.btn_mute)
        action_row.addWidget(self.btn_auto_copy)
        action_row.addWidget(self.btn_auto_paste)
        action_row.addWidget(self.btn_clear)
        transcript_body.addLayout(action_row)
        main_layout.addWidget(transcript_panel)

        history_panel, history_body = self._make_panel(
            "History and Log",
            "History and diagnostics share one compact panel.",
            collapsible=True,
            expanded=False,
        )
        data_tabs = QTabWidget()
        data_tabs.setObjectName("DataTabs")
        data_tabs.addTab(self.history_list, "History")
        data_tabs.addTab(self.log, "System Log")
        history_body.addWidget(data_tabs, 1)

        main_layout.addWidget(history_panel, 1)

        self._apply_panel_shadow(hero_panel, "#020914")
        self.setCentralWidget(container)
        self._apply_theme()

        self.load_user_settings()
        self._update_action_buttons()
        self._refresh_summary_buttons()

        self.btn_auto_copy.toggled.connect(lambda _: self._schedule_save())
        self.btn_auto_paste.toggled.connect(lambda _: self._schedule_save())
        self.btn_history_mode.toggled.connect(lambda _: self._schedule_save())
        self.btn_mute.toggled.connect(lambda _: self._schedule_save())
        self.device_combo.currentTextChanged.connect(lambda _: self._schedule_save())
        self.input_device_combo.currentIndexChanged.connect(lambda _: self._update_action_buttons())
        self.input_device_combo.currentIndexChanged.connect(lambda _: self._schedule_save())
        self.compute_type_combo.currentTextChanged.connect(lambda _: self._schedule_save())
        self.language_edit.textChanged.connect(lambda _: self._schedule_save())
        self.beam_size.valueChanged.connect(lambda _: self._schedule_save())
        self.temperature.valueChanged.connect(lambda _: self._schedule_save())
        self.prompt_box.textChanged.connect(self._schedule_save)
        self.use_silero.toggled.connect(lambda _: self._schedule_save())
        self.webrtc_sensitivity.valueChanged.connect(lambda _: self._schedule_save())
        self.rms_threshold.valueChanged.connect(lambda _: self._schedule_save())
        self.silence_sec.valueChanged.connect(lambda _: self._schedule_save())
        self.min_recording.valueChanged.connect(lambda _: self._schedule_save())
        self.mic_gain.valueChanged.connect(lambda _: self._schedule_save())
        self.ensure_uppercase.toggled.connect(lambda _: self._schedule_save())
        self.ensure_period.toggled.connect(lambda _: self._schedule_save())
        self.history_limit.valueChanged.connect(lambda _: self._schedule_save())

        self.reload_input_devices()

    def _make_field_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("FieldLabel")
        return label

    def _set_summary_button(self, button: QPushButton, title: str, value: str):
        button.setText(f"{title}\n{value}")

    def _trim_summary(self, text: str, limit: int = 88) -> str:
        text = " ".join((text or "").split())
        if not text:
            return "Not set"
        return text if len(text) <= limit else text[: limit - 3] + "..."

    def _refresh_summary_buttons(self):
        model_text = self._trim_summary(self.model_path.text().strip() or "No model selected")
        mic_text = self.input_device_combo.currentText().strip() or "No microphone selected"
        runtime_text = (
            f"device={self.device_combo.currentText()} | "
            f"compute={self.compute_type_combo.currentText()} | "
            f"lang={self.language_edit.text().strip() or 'auto'} | "
            f"beam={self.beam_size.value()} | "
            f"temp={self.temperature.value():.2f}"
        )
        detect_text = (
            f"silero={'on' if self.use_silero.isChecked() else 'off'} | "
            f"webrtc={self.webrtc_sensitivity.value()} | "
            f"gate={self.rms_threshold.value()} | "
            f"silence={self.silence_sec.value():.1f}s | "
            f"min={self.min_recording.value():.1f}s | "
            f"gain={self.mic_gain.value():.1f}x | "
            f"history={self.history_limit.value()}"
        )
        normalize_parts = []
        if self.ensure_uppercase.isChecked():
            normalize_parts.append("uppercase")
        if self.ensure_period.isChecked():
            normalize_parts.append("period")
        normalize_text = ", ".join(normalize_parts) if normalize_parts else "disabled"
        prompt_text = self._trim_summary(self.prompt_box.toPlainText().strip() or "No initial prompt")
        rules = parse_rewrite_rules(self.rules_box.toPlainText())
        rules_text = f"{len(rules)} rules configured" if rules else "No rewrite rules"

        self._set_summary_button(self.summary_model_btn, "Model", model_text)
        self._set_summary_button(self.summary_mic_btn, "Microphone", self._trim_summary(mic_text))
        self._set_summary_button(self.summary_runtime_btn, "Runtime", self._trim_summary(runtime_text))
        self._set_summary_button(
            self.summary_normalize_btn,
            "Detection and Normalize",
            self._trim_summary(f"{detect_text} | normalize={normalize_text}", 110),
        )
        self._set_summary_button(self.summary_prompt_btn, "Initial Prompt", prompt_text)
        self._set_summary_button(self.summary_rules_btn, "Live Rewrite Rules", rules_text)

    def _popup_dialog(self, title: str, min_width: int = 620) -> tuple[QDialog, QVBoxLayout]:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setModal(True)
        dialog.resize(min_width, 320)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        return dialog, layout

    def edit_model_settings(self):
        dialog, layout = self._popup_dialog("Edit Model", 760)
        path_edit = QLineEdit(self.model_path.text().strip())
        path_edit.setPlaceholderText("Enter a local faster-whisper folder or model name")
        model_choice = QComboBox()
        for index, model_name in enumerate(BUILTIN_WHISPER_MODELS):
            label = model_name
            if index == 0:
                label = f"{model_name} (Recommended)"
            model_choice.addItem(label, model_name)
        custom_index = model_choice.count()
        model_choice.addItem("Custom / Local Folder", "")
        browse_btn = QPushButton("Browse")
        browse_btn.setObjectName("GhostButton")
        updating_choice = {"value": False}

        def sync_choice_from_text():
            if updating_choice["value"]:
                return
            current_text = path_edit.text().strip()
            match_index = next(
                (index for index, model_name in enumerate(BUILTIN_WHISPER_MODELS) if model_name == current_text),
                custom_index,
            )
            updating_choice["value"] = True
            model_choice.setCurrentIndex(match_index)
            updating_choice["value"] = False

        def apply_choice(index: int):
            if updating_choice["value"] or index < 0:
                return
            selected_model = str(model_choice.itemData(index) or "").strip()
            if not selected_model:
                return
            updating_choice["value"] = True
            path_edit.setText(selected_model)
            updating_choice["value"] = False

        model_choice.currentIndexChanged.connect(apply_choice)
        path_edit.textChanged.connect(lambda _: sync_choice_from_text())
        sync_choice_from_text()

        layout.addWidget(self._make_field_label("Built-in Models"))
        layout.addWidget(model_choice)
        row = QHBoxLayout()
        row.addWidget(path_edit, 1)
        row.addWidget(browse_btn)
        layout.addWidget(self._make_field_label("Model Path or Name"))
        layout.addLayout(row)

        def browse():
            folder = QFileDialog.getExistingDirectory(dialog, "Select Model Folder", path_edit.text().strip())
            if folder:
                path_edit.setText(folder.strip())

        browse_btn.clicked.connect(browse)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.model_path.setText(path_edit.text().strip())
            self.save_user_settings()
            self._update_action_buttons()
            self._refresh_summary_buttons()

    def edit_audio_settings(self):
        dialog, layout = self._popup_dialog("Edit Microphone", 760)
        mic_combo = QComboBox()
        for index in range(self.input_device_combo.count()):
            mic_combo.addItem(self.input_device_combo.itemText(index), self.input_device_combo.itemData(index))
        current_data = self.input_device_combo.currentData()
        restored_index = mic_combo.findData(current_data)
        if restored_index >= 0:
            mic_combo.setCurrentIndex(restored_index)
        refresh_btn = QPushButton("Refresh Mics")
        refresh_btn.setObjectName("GhostButton")
        row = QHBoxLayout()
        row.addWidget(mic_combo, 1)
        row.addWidget(refresh_btn)
        layout.addWidget(self._make_field_label("Microphone"))
        layout.addLayout(row)

        def refresh_popup_mics():
            mic_combo.clear()
            try:
                devices = sd.query_devices()
            except Exception as exc:
                self._log(f"[WARN] Failed to list microphones: {exc}")
                mic_combo.addItem(f"Default input only ({exc})", None)
                return
            found = False
            for index, device in enumerate(devices):
                max_inputs = int(device.get("max_input_channels", 0) or 0)
                if max_inputs <= 0:
                    continue
                found = True
                try:
                    hostapi_name = sd.query_hostapis(device.get("hostapi"))["name"]
                except Exception:
                    hostapi_name = "Unknown"
                mic_combo.addItem(f"{index}: {device['name']} [{hostapi_name}]", index)
            if not found:
                mic_combo.addItem("No microphone devices found", None)

        refresh_btn.clicked.connect(refresh_popup_mics)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._preferred_input_device_index = mic_combo.currentData()
            self.reload_input_devices()
            restored_index = self.input_device_combo.findData(self._preferred_input_device_index)
            if restored_index >= 0:
                self.input_device_combo.setCurrentIndex(restored_index)
            self.save_user_settings()
            self._refresh_summary_buttons()

    def edit_runtime_settings(self):
        dialog, layout = self._popup_dialog("Edit Runtime Settings", 680)
        form = QFormLayout()
        form.setSpacing(10)
        device_combo = QComboBox()
        device_combo.addItems(["cuda", "cpu"])
        device_combo.setCurrentText(self.device_combo.currentText())
        compute_combo = QComboBox()
        compute_combo.addItems(["auto", "default", "float16", "int8", "int8_float16"])
        compute_combo.setCurrentText(self.compute_type_combo.currentText())
        language_edit = QLineEdit(self.language_edit.text().strip())
        beam_spin = QSpinBox()
        beam_spin.setRange(1, 30)
        beam_spin.setValue(self.beam_size.value())
        temperature_spin = QDoubleSpinBox()
        temperature_spin.setRange(0.0, 1.0)
        temperature_spin.setSingleStep(0.05)
        temperature_spin.setDecimals(2)
        temperature_spin.setValue(self.temperature.value())
        silero_check = QCheckBox("Silero end-of-speech")
        silero_check.setChecked(self.use_silero.isChecked())
        webrtc_spin = QSpinBox()
        webrtc_spin.setRange(0, 3)
        webrtc_spin.setValue(self.webrtc_sensitivity.value())
        rms_spin = QSpinBox()
        rms_spin.setRange(100, 5000)
        rms_spin.setSingleStep(50)
        rms_spin.setValue(self.rms_threshold.value())
        calibrate_btn = QPushButton("Voice Calibrate")
        calibrate_btn.setObjectName("GhostButton")
        noise_hint = QLabel("Measure your normal speaking level, with ambient noise as a safety floor.")
        noise_hint.setObjectName("HintLabel")
        silence_spin = QDoubleSpinBox()
        silence_spin.setRange(0.1, 10.0)
        silence_spin.setSingleStep(0.1)
        silence_spin.setValue(self.silence_sec.value())
        min_rec_spin = QDoubleSpinBox()
        min_rec_spin.setRange(0.1, 30.0)
        min_rec_spin.setSingleStep(0.1)
        min_rec_spin.setValue(self.min_recording.value())
        gain_spin = QDoubleSpinBox()
        gain_spin.setRange(1.0, 4.0)
        gain_spin.setSingleStep(0.1)
        gain_spin.setSuffix("x")
        gain_spin.setValue(self.mic_gain.value())
        noise_row_widget = QWidget()
        noise_row = QHBoxLayout(noise_row_widget)
        noise_row.setContentsMargins(0, 0, 0, 0)
        noise_row.setSpacing(8)
        noise_row.addWidget(rms_spin, 1)
        noise_row.addWidget(calibrate_btn)

        form.addRow("Device", device_combo)
        form.addRow("Compute", compute_combo)
        form.addRow("Language", language_edit)
        form.addRow("Beam", beam_spin)
        form.addRow("Temperature", temperature_spin)
        form.addRow("", silero_check)
        form.addRow("WebRTC", webrtc_spin)
        form.addRow("Noise Gate", noise_row_widget)
        form.addRow("", noise_hint)
        form.addRow("Silence", silence_spin)
        form.addRow("Min Recording", min_rec_spin)
        form.addRow("Mic Gain", gain_spin)
        layout.addLayout(form)

        def calibrate_noise():
            try:
                gate, detail = self._auto_calibrate_noise_gate(
                    self.selected_input_device_index(),
                    float(gain_spin.value()),
                )
            except Exception as exc:
                if str(exc) == "Calibration cancelled.":
                    return
                QMessageBox.warning(dialog, "Calibration Failed", str(exc))
                return
            rms_spin.setValue(gate)
            noise_hint.setText(detail)

        calibrate_btn.clicked.connect(calibrate_noise)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.device_combo.setCurrentText(device_combo.currentText())
            self.compute_type_combo.setCurrentText(compute_combo.currentText())
            self.language_edit.setText(language_edit.text().strip())
            self.beam_size.setValue(beam_spin.value())
            self.temperature.setValue(temperature_spin.value())
            self.use_silero.setChecked(silero_check.isChecked())
            self.webrtc_sensitivity.setValue(webrtc_spin.value())
            self.rms_threshold.setValue(rms_spin.value())
            self.silence_sec.setValue(silence_spin.value())
            self.min_recording.setValue(min_rec_spin.value())
            self.mic_gain.setValue(gain_spin.value())
            self.save_user_settings()
            self._refresh_summary_buttons()

    def _capture_rms_samples(self, device_index: int, mic_gain: float, duration_seconds: float) -> list[float]:
        rms_samples: list[float] = []

        def callback(indata, frames, callback_time, status):
            if status:
                self._log(f"[WARN] Noise calibration input status: {status}")
            level = pcm_rms(bytes(indata), mic_gain)
            if level > 0:
                rms_samples.append(level)

        stream = None
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                dtype="int16",
                channels=1,
                device=device_index,
                blocksize=int(SAMPLE_RATE * 0.05),
                callback=callback,
            )
            stream.start()
            end_at = time.monotonic() + duration_seconds
            while time.monotonic() < end_at:
                QApplication.processEvents()
                time.sleep(0.05)
        except Exception as exc:
            raise RuntimeError(f"Unable to read microphone for calibration: {exc}") from exc
        finally:
            try:
                if stream is not None:
                    stream.stop()
                    stream.close()
            except Exception:
                self._log("[WARN] Noise calibration stream cleanup failed.")
            QApplication.restoreOverrideCursor()

        if not rms_samples:
            raise RuntimeError("Calibration captured no usable audio. Check your microphone.")
        return rms_samples

    def _auto_calibrate_noise_gate(self, device_index: int | None, mic_gain: float) -> tuple[int, str]:
        if self._is_auto_running() or self._is_manual_running():
            raise RuntimeError("Stop recording before running noise calibration.")
        if device_index is None:
            raise RuntimeError("Select a microphone first.")

        quiet_reply = QMessageBox.question(
            self,
            "Voice Calibration",
            "Step 1 of 2:\nStay quiet for 1.5 seconds so the app can measure room noise.\n\nPress OK when ready.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Ok,
        )
        if quiet_reply != QMessageBox.StandardButton.Ok:
            raise RuntimeError("Calibration cancelled.")
        quiet_samples = self._capture_rms_samples(device_index, mic_gain, NOISE_CALIBRATION_QUIET_SECONDS)

        speech_reply = QMessageBox.question(
            self,
            "Voice Calibration",
            "Step 2 of 2:\nSpeak at your normal volume for 2 seconds.\n\nPress OK and start speaking immediately.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Ok,
        )
        if speech_reply != QMessageBox.StandardButton.Ok:
            raise RuntimeError("Calibration cancelled.")
        speech_samples = self._capture_rms_samples(device_index, mic_gain, NOISE_CALIBRATION_SPEECH_SECONDS)

        ambient = float(np.percentile(quiet_samples, 75))
        ambient_peak = float(np.percentile(quiet_samples, 95))
        speech_floor = float(np.percentile(speech_samples, 35))
        speech_mid = float(np.percentile(speech_samples, 60))
        speech_peak = float(np.percentile(speech_samples, 90))

        # Use normal speaking level as the primary trigger target while keeping
        # enough clearance above room noise to avoid false starts.
        recommended = max(
            500.0,
            ambient * 2.8,
            ambient_peak + 180.0,
            speech_floor * 0.72,
            speech_mid * 0.48,
            speech_peak * 0.36,
        )
        gate = int(min(5000, max(100, round(recommended / 50.0) * 50)))
        detail = (
            f"Noise {ambient:.0f}/{ambient_peak:.0f}, speech {speech_mid:.0f}. "
            f"Recommended Noise Gate {gate}."
        )
        self._log(
            "[INFO] Voice calibration finished. "
            f"ambient={ambient:.0f}/{ambient_peak:.0f}, "
            f"speech={speech_floor:.0f}/{speech_mid:.0f}/{speech_peak:.0f}, gate={gate}"
        )
        return gate, detail

    def edit_normalize_settings(self):
        dialog, layout = self._popup_dialog("Edit Normalize and History", 560)
        uppercase_check = QCheckBox("Sentence starts uppercase")
        uppercase_check.setChecked(self.ensure_uppercase.isChecked())
        period_check = QCheckBox("Sentence ends with period")
        period_check.setChecked(self.ensure_period.isChecked())
        history_spin = QSpinBox()
        history_spin.setRange(10, 5000)
        history_spin.setValue(self.history_limit.value())
        form = QFormLayout()
        form.addRow("", uppercase_check)
        form.addRow("", period_check)
        form.addRow("History Limit", history_spin)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.ensure_uppercase.setChecked(uppercase_check.isChecked())
            self.ensure_period.setChecked(period_check.isChecked())
            self.history_limit.setValue(history_spin.value())
            self.save_user_settings()
            self._refresh_summary_buttons()

    def _edit_large_text(self, title: str, source: QPlainTextEdit, placeholder: str = ""):
        dialog, layout = self._popup_dialog(title, 760)
        editor = QPlainTextEdit()
        editor.setPlainText(source.toPlainText())
        editor.setPlaceholderText(placeholder)
        layout.addWidget(editor, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            source.setPlainText(editor.toPlainText())
            self.save_user_settings()
            self._refresh_summary_buttons()

    def edit_prompt_settings(self):
        self._edit_large_text(
            "Edit Initial Prompt",
            self.prompt_box,
            "Optional initial prompt for names, jargon, or language hints.",
        )

    def edit_rules_settings(self):
        self._edit_large_text(
            "Edit Live Rewrite Rules",
            self.rules_box,
            "One rule per line using A->B or A=B. Lines starting with # are ignored.",
        )

    def _make_panel(
        self,
        title: str,
        subtitle: str,
        collapsible: bool = False,
        expanded: bool = True,
    ) -> tuple[QFrame, QVBoxLayout]:
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        title_label = QLabel(title)
        title_label.setObjectName("PanelTitle")
        header_row.addWidget(title_label)
        header_row.addStretch(1)

        toggle_btn = None
        if collapsible:
            toggle_btn = QToolButton()
            toggle_btn.setObjectName("PanelToggle")
            toggle_btn.setText("Show")
            toggle_btn.setCheckable(True)
            toggle_btn.setChecked(expanded)
            header_row.addWidget(toggle_btn, 0, Qt.AlignmentFlag.AlignRight)

        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("PanelSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addLayout(header_row)
        layout.addWidget(subtitle_label)

        body_container = QWidget()
        body = QVBoxLayout()
        body.setSpacing(10)
        body.setContentsMargins(0, 0, 0, 0)
        body_container.setLayout(body)
        layout.addWidget(body_container, 1)

        if toggle_btn is not None:
            toggle_btn.toggled.connect(
                lambda checked, container=body_container, subtitle_box=subtitle_label, button=toggle_btn:
                self._set_panel_expanded(container, subtitle_box, button, checked)
            )
            self._set_panel_expanded(body_container, subtitle_label, toggle_btn, expanded)

        self._apply_panel_shadow(panel)
        return panel, body

    def _set_panel_expanded(self, body: QWidget, subtitle: QLabel, button: QToolButton, expanded: bool):
        body.setVisible(expanded)
        subtitle.setVisible(expanded)
        button.setText("Hide" if expanded else "Show")

    def _apply_panel_shadow(self, widget: QWidget, color: str = "#000000"):
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 8)
        shadow_color = QColor(color)
        shadow_color.setAlpha(32)
        shadow.setColor(shadow_color)
        widget.setGraphicsEffect(shadow)

    def _apply_theme(self):
        self.setStyleSheet(
            """
            QWidget#CentralWidget, QMainWindow#MainWindow, QDialog {
                background-color: #ededed;
                color: #111111;
            }
            QFrame#HeroPanel {
                border: 1px solid #d4d4d4;
                border-radius: 22px;
                background-color: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 #ffffff,
                    stop: 0.60 #f7f7f7,
                    stop: 1 #efefef
                );
            }
            QFrame#StatusShell, QFrame#Panel {
                border: 1px solid #d3d3d3;
                border-radius: 22px;
                background-color: #f8f8f8;
            }
            QLabel#EyebrowLabel {
                color: #777777;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#HeroTitle {
                color: #111111;
                font-size: 20px;
                font-weight: 700;
            }
            QLabel#HeroSubtitle {
                color: #6b6b6b;
                font-size: 11px;
            }
            QLabel#PanelTitle {
                color: #121212;
                font-size: 14px;
                font-weight: 700;
            }
            QLabel#PanelSubtitle {
                color: #707070;
                font-size: 11px;
            }
            QPushButton#SummaryButton {
                text-align: left;
                border: 1px solid #d3d3d3;
                border-radius: 16px;
                background-color: #fbfbfb;
                color: #151515;
                padding: 12px 14px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#SummaryButton:hover {
                border: 1px solid #111111;
                background-color: #ffffff;
            }
            QLabel#PanelMiniTitle {
                color: #1a1a1a;
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QLabel#FieldLabel, QLabel#InfoLabel, QLabel#HintLabel {
                color: #6f6f6f;
                font-size: 12px;
                font-weight: 600;
            }
            QLabel#InfoValue {
                color: #111111;
                font-size: 12px;
                font-weight: 600;
            }
            QLabel#StageLabel {
                color: #111111;
                font-size: 12px;
                font-weight: 700;
                padding: 5px 10px;
                border-radius: 13px;
                background-color: #f1f1f1;
                border: 1px solid #cfcfcf;
            }
            QToolButton#PanelToggle {
                color: #161616;
                border: 1px solid #cfcfcf;
                border-radius: 14px;
                background-color: #f7f7f7;
                padding: 5px 14px;
                font-size: 11px;
                font-weight: 700;
            }
            QToolButton#PanelToggle:hover {
                border: 1px solid #111111;
            }
            QLabel#StatusLed {
                border: 1px solid #cfcfcf;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget {
                color: #111111;
                border: 1px solid #d0d0d0;
                border-radius: 16px;
                background-color: #ffffff;
                padding: 8px 10px;
                selection-background-color: #111111;
                selection-color: #ffffff;
            }
            QPlainTextEdit#TranscriptBox {
                font-size: 15px;
                background-color: #ffffff;
                border: 1px solid #d0d0d0;
            }
            QListWidget#HistoryList, QPlainTextEdit#LogBox {
                background-color: #ffffff;
            }
            QTabWidget#DataTabs::pane {
                border: 1px solid #d0d0d0;
                border-radius: 16px;
                background-color: #ffffff;
                top: -1px;
            }
            QTabWidget#DataTabs QTabBar::tab {
                background-color: #f1f1f1;
                color: #666666;
                padding: 7px 14px;
                margin-right: 4px;
                border-top-left-radius: 12px;
                border-top-right-radius: 12px;
                border: 1px solid #d0d0d0;
            }
            QTabWidget#DataTabs QTabBar::tab:selected {
                background-color: #111111;
                color: #ffffff;
                border: 1px solid #111111;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus, QListWidget:focus {
                border: 1px solid #111111;
            }
            QComboBox::drop-down {
                border: none;
                width: 28px;
            }
            QComboBox::down-arrow {
                image: none;
                width: 0;
                height: 0;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 7px solid #111111;
                margin-right: 8px;
            }
            QAbstractItemView {
                color: #111111;
                background-color: #ffffff;
                border: 1px solid #d0d0d0;
                selection-background-color: #111111;
                selection-color: #ffffff;
            }
            QPushButton {
                color: #111111;
                border: 1px solid #d0d0d0;
                border-radius: 16px;
                background-color: #ffffff;
                padding: 8px 14px;
                font-size: 12px;
                font-weight: 700;
            }
            QPushButton:hover {
                border: 1px solid #111111;
                background-color: #f8f8f8;
            }
            QPushButton:pressed {
                background-color: #ececec;
            }
            QPushButton:disabled {
                color: #9a9a9a;
                border: 1px solid #e0e0e0;
                background-color: #f3f3f3;
            }
            QPushButton#PrimaryButton {
                background-color: #111111;
                color: #ffffff;
                border: 1px solid #111111;
            }
            QPushButton#PrimaryButton:hover {
                background-color: #1b1b1b;
                color: #ffffff;
                border: 1px solid #1b1b1b;
            }
            QPushButton#PrimaryButton:pressed {
                background-color: #2f2f2f;
                color: #ffffff;
                border: 1px solid #2f2f2f;
            }
            QPushButton#PrimaryButton:checked {
                background-color: #2a2a2a;
                color: #ffffff;
                border: 1px solid #2a2a2a;
            }
            QPushButton#SecondaryButton {
                background-color: #ffffff;
                color: #111111;
                border: 1px solid #d0d0d0;
            }
            QPushButton#SecondaryButton:hover {
                background-color: #f5f5f5;
                color: #111111;
                border: 1px solid #111111;
            }
            QPushButton#SecondaryButton:checked {
                background-color: #111111;
                color: #ffffff;
                border: 1px solid #111111;
            }
            QPushButton#SecondaryButton:checked:hover {
                background-color: #1b1b1b;
                color: #ffffff;
                border: 1px solid #1b1b1b;
            }
            QPushButton#WarningButton:hover {
                background-color: #efefef;
                color: #111111;
                border: 1px solid #111111;
            }
            QPushButton#WarningButton:checked {
                background-color: #4a4a4a;
                color: #ffffff;
                border: 1px solid #4a4a4a;
            }
            QPushButton#WarningButton:checked:hover {
                background-color: #5a5a5a;
                color: #ffffff;
                border: 1px solid #5a5a5a;
            }
            QPushButton#ToggleButton:hover {
                background-color: #f5f5f5;
                color: #111111;
                border: 1px solid #111111;
            }
            QPushButton#ToggleButton:checked {
                background-color: #111111;
                border: 1px solid #111111;
                color: #ffffff;
            }
            QPushButton#ToggleButton:checked:hover {
                background-color: #1b1b1b;
                border: 1px solid #1b1b1b;
                color: #ffffff;
            }
            QPushButton#GhostButton {
                background-color: #f5f5f5;
            }
            QPushButton#GhostButton:hover {
                background-color: #efefef;
                color: #111111;
                border: 1px solid #111111;
            }
            QCheckBox {
                spacing: 8px;
                color: #1b1b1b;
                font-size: 12px;
                font-weight: 600;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 6px;
                border: 1px solid #bdbdbd;
                background-color: #ffffff;
            }
            QCheckBox::indicator:checked {
                background-color: #111111;
                border: 1px solid #111111;
            }
            QScrollBar:vertical {
                width: 12px;
                margin: 8px 0 8px 0;
                background: transparent;
            }
            QScrollBar::handle:vertical {
                min-height: 28px;
                border-radius: 6px;
                background: #bcbcbc;
            }
            QScrollBar::handle:vertical:hover {
                background: #8f8f8f;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            """
        )

    def on_rules_changed(self):
        self._rewrite_rules = parse_rewrite_rules(self.rules_box.toPlainText())
        self._refresh_summary_buttons()
        self._schedule_save()

    def _schedule_save(self):
        self._save_timer.start(350)

    def browse_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Model Folder")
        if folder:
            self.model_path.setText(folder.strip())
            self.save_user_settings()
            self._refresh_summary_buttons()

    def reload_input_devices(self):
        previous = self.input_device_combo.currentData()
        preferred = previous if previous is not None else self._preferred_input_device_index
        self.input_device_combo.blockSignals(True)
        self.input_device_combo.clear()

        try:
            devices = sd.query_devices()
        except Exception as exc:
            self.input_device_combo.addItem(f"Default input only ({exc})", None)
            self.input_device_combo.blockSignals(False)
            self._update_action_buttons()
            self._log(f"[WARN] Failed to list microphones: {exc}")
            return

        found = False
        for index, device in enumerate(devices):
            max_inputs = int(device.get("max_input_channels", 0) or 0)
            if max_inputs <= 0:
                continue
            found = True
            hostapi = device.get("hostapi")
            hostapi_name = ""
            try:
                hostapi_name = sd.query_hostapis(hostapi)["name"]
            except Exception:
                hostapi_name = "Unknown"
            label = f"{index}: {device['name']} [{hostapi_name}]"
            self.input_device_combo.addItem(label, index)

        if not found:
            self.input_device_combo.addItem("No microphone devices found", None)

        restored_index = self.input_device_combo.findData(preferred)
        if restored_index >= 0:
            self.input_device_combo.setCurrentIndex(restored_index)
        elif self.input_device_combo.count() > 0:
            self.input_device_combo.setCurrentIndex(0)

        self.input_device_combo.blockSignals(False)
        self._update_action_buttons()
        self._refresh_summary_buttons()

    def selected_input_device_index(self):
        data = self.input_device_combo.currentData()
        if data is None:
            return None
        try:
            return int(data)
        except Exception:
            return None

    def _has_model(self):
        return bool(self.model_path.text().strip())

    def _is_auto_running(self):
        return bool(self.auto_thread and self.auto_thread.isRunning())

    def _is_manual_running(self):
        return bool(self.manual_thread and self.manual_thread.isRunning())

    def _update_action_buttons(self):
        has_model = self._has_model()
        has_mic = self.selected_input_device_index() is not None
        self.btn_toggle.setEnabled(has_model and has_mic and not self._is_manual_running())
        self.btn_manual.setEnabled(has_model and has_mic and not self._is_auto_running())

    def set_controls_enabled(self, enabled: bool):
        self.model_path.setEnabled(enabled)
        self.btn_browse.setEnabled(enabled)
        self.input_device_combo.setEnabled(enabled)
        self.btn_refresh_input.setEnabled(enabled)
        self.summary_model_btn.setEnabled(enabled)
        self.summary_mic_btn.setEnabled(enabled)
        self.summary_runtime_btn.setEnabled(enabled)
        self.summary_normalize_btn.setEnabled(enabled)
        self.btn_reset_defaults.setEnabled(enabled)
        self.device_combo.setEnabled(enabled)
        self.compute_type_combo.setEnabled(enabled)
        self.language_edit.setEnabled(enabled)
        self.beam_size.setEnabled(enabled)
        self.use_silero.setEnabled(enabled)
        self.webrtc_sensitivity.setEnabled(enabled)
        self.silence_sec.setEnabled(enabled)
        self.min_recording.setEnabled(enabled)
        self.mic_gain.setEnabled(enabled)
        self.ensure_uppercase.setEnabled(enabled)
        self.ensure_period.setEnabled(enabled)
        self.history_limit.setEnabled(enabled)
        self.prompt_box.setEnabled(True)
        self.rules_box.setEnabled(True)
        self.summary_prompt_btn.setEnabled(True)
        self.summary_rules_btn.setEnabled(True)

    def load_user_settings(self):
        shared_defaults = merged_defaults(DESKTOP_DEFAULT_OVERRIDES)
        defaults = self._desktop_default_settings()
        if not SETTINGS_FILE.exists():
            self._apply_settings(defaults)
            return
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            self._log("[WARN] Failed to read settings. Using defaults.")
            self._apply_settings(defaults)
            return
        merged = dict(defaults)
        merged.update({key: value for key, value in (data or {}).items() if key in defaults})
        merged["history_mode"] = "manual"
        merged["model_path"], model_changed = normalize_model_setting(
            merged.get("model_path", ""),
            shared_defaults["model"],
        )
        self._apply_settings(merged)
        if model_changed:
            self.save_user_settings()

    def _desktop_default_settings(self) -> dict:
        shared_defaults = merged_defaults(DESKTOP_DEFAULT_OVERRIDES)
        return {
            "model_path": shared_defaults["model"],
            "input_device_index": None,
            "device": shared_defaults["device"],
            "compute_type": shared_defaults["compute_type"],
            "language": shared_defaults["language"],
            "beam_size": shared_defaults["beam_size"],
            "temperature": shared_defaults["temperature"],
            "initial_prompt": shared_defaults["initial_prompt"],
            "rewrite_rules": "",
            "use_silero": True,
            "webrtc_sensitivity": shared_defaults["webrtc_sensitivity"],
            "rms_threshold": shared_defaults["rms_threshold"],
            "silence_sec": shared_defaults["post_speech_silence_duration"],
            "min_recording": shared_defaults["min_length_of_recording"],
            "mic_gain": shared_defaults["mic_gain"],
            "manual_partial_interval_ms": shared_defaults["manual_partial_interval_ms"],
            "manual_partial_enabled": shared_defaults["manual_partial_enabled"],
            "auto_live_preview_enabled": shared_defaults["auto_live_preview_enabled"],
            "ensure_uppercase": shared_defaults["ensure_uppercase"],
            "ensure_period": shared_defaults["ensure_period"],
            "history_limit": shared_defaults["history_limit"],
            "history_mode": "manual",
            "auto_copy": False,
            "auto_paste": False,
            "muted": False,
        }

    def reset_to_defaults(self):
        if self._is_auto_running() or self._is_manual_running():
            QMessageBox.warning(self, "Busy", "Stop recording before resetting settings.")
            return

        reply = QMessageBox.question(
            self,
            "Reset to Defaults",
            "This will clear saved desktop settings and reload config.py defaults. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            if SETTINGS_FILE.exists():
                SETTINGS_FILE.unlink()
        except Exception as exc:
            QMessageBox.warning(self, "Reset Failed", f"Could not clear saved settings:\n{exc}")
            return

        self._apply_settings(self._desktop_default_settings())
        self._preferred_input_device_index = None
        self.reload_input_devices()
        self._log("[INFO] Reset desktop settings to defaults.")

    def _apply_settings(self, data: dict):
        self.model_path.setText(str(data.get("model_path", "")).strip())
        input_device_index = data.get("input_device_index")
        self._preferred_input_device_index = input_device_index
        restored_index = self.input_device_combo.findData(input_device_index)
        if restored_index >= 0:
            self.input_device_combo.setCurrentIndex(restored_index)
        device = str(data.get("device", "cuda")).strip().lower()
        if device in {"cuda", "cpu"}:
            self.device_combo.setCurrentText(device)
        compute = str(data.get("compute_type", "auto")).strip()
        if compute in {"auto", "default", "float16", "int8", "int8_float16"}:
            self.compute_type_combo.setCurrentText(compute)
        self.language_edit.setText(str(data.get("language", "yue")).strip())
        self.beam_size.setValue(int(data.get("beam_size", 2)))
        self.temperature.setValue(float(data.get("temperature", 0.1)))
        self.prompt_box.setPlainText(str(data.get("initial_prompt", "") or ""))
        self.rules_box.setPlainText(str(data.get("rewrite_rules", "") or ""))
        self.use_silero.setChecked(bool(data.get("use_silero", True)))
        self.webrtc_sensitivity.setValue(int(data.get("webrtc_sensitivity", 3)))
        self.rms_threshold.setValue(int(data.get("rms_threshold", 450)))
        self.silence_sec.setValue(float(data.get("silence_sec", 1.0)))
        self.min_recording.setValue(float(data.get("min_recording", 0.3)))
        self.mic_gain.setValue(float(data.get("mic_gain", 1.8)))
        self.ensure_uppercase.setChecked(bool(data.get("ensure_uppercase", False)))
        self.ensure_period.setChecked(bool(data.get("ensure_period", False)))
        self.history_limit.setValue(int(data.get("history_limit", 200)))
        self._set_history_mode(str(data.get("history_mode", "manual")))
        self.btn_auto_copy.setChecked(bool(data.get("auto_copy", False)))
        self.btn_auto_paste.setChecked(bool(data.get("auto_paste", False)))
        self.btn_mute.setChecked(bool(data.get("muted", False)))
        self._manual_partial_interval_ms = int(data.get("manual_partial_interval_ms", 900))
        self._manual_partial_enabled = False
        self._auto_live_preview_enabled = False
        self._refresh_summary_buttons()

    def save_user_settings(self):
        data = {
            "model_path": self.model_path.text().strip(),
            "input_device_index": self.selected_input_device_index(),
            "device": self.device_combo.currentText(),
            "compute_type": self.compute_type_combo.currentText(),
            "language": self.language_edit.text().strip(),
            "beam_size": int(self.beam_size.value()),
            "temperature": float(self.temperature.value()),
            "initial_prompt": self.prompt_box.toPlainText().strip(),
            "rewrite_rules": self.rules_box.toPlainText(),
            "use_silero": bool(self.use_silero.isChecked()),
            "webrtc_sensitivity": int(self.webrtc_sensitivity.value()),
            "rms_threshold": int(self.rms_threshold.value()),
            "silence_sec": float(self.silence_sec.value()),
            "min_recording": float(self.min_recording.value()),
            "mic_gain": float(self.mic_gain.value()),
            "manual_partial_interval_ms": int(self._manual_partial_interval_ms),
            "manual_partial_enabled": bool(self._manual_partial_enabled),
            "auto_live_preview_enabled": bool(self._auto_live_preview_enabled),
            "ensure_uppercase": bool(self.ensure_uppercase.isChecked()),
            "ensure_period": bool(self.ensure_period.isChecked()),
            "history_limit": int(self.history_limit.value()),
            "history_mode": self._history_mode(),
            "auto_copy": bool(self.btn_auto_copy.isChecked()),
            "auto_paste": bool(self.btn_auto_paste.isChecked()),
            "muted": bool(self.btn_mute.isChecked()),
        }
        try:
            SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            self._log("[WARN] Failed to save settings.")

    def _resolved_compute_type(self, device: str):
        compute = self.compute_type_combo.currentText().strip()
        if compute == "auto":
            return "float16" if device == "cuda" else "int8"
        return compute

    def _resolved_realtimestt_compute_type(self, device: str):
        requested = self._resolved_compute_type(device)
        if device == "cuda" and requested != "int8":
            return "int8"
        return requested

    def on_toggle(self, checked: bool):
        if checked:
            if not self._has_model():
                QMessageBox.warning(self, "Missing Model", "Please choose a model path or model name first.")
                self.btn_toggle.blockSignals(True)
                self.btn_toggle.setChecked(False)
                self.btn_toggle.blockSignals(False)
                return
            self.btn_toggle.setText("Stop")
            self.start_recording()
        else:
            self.btn_toggle.setText("Start")
            self.stop_recording()

    def on_manual_toggle(self, checked: bool):
        if checked:
            if not self._has_model():
                QMessageBox.warning(self, "Missing Model", "Please choose a model path or model name first.")
                self.btn_manual.blockSignals(True)
                self.btn_manual.setChecked(False)
                self.btn_manual.blockSignals(False)
                return
            self.btn_manual.setText("Stop + Transcribe")
            self.start_manual_recording()
        else:
            self.btn_manual.setText("Manual Rec")
            self.stop_manual_recording()

    def start_recording(self):
        if self._is_auto_running():
            return
        self.save_user_settings()
        self.set_controls_enabled(False)
        self.btn_manual.setEnabled(False)
        self.btn_mute.setEnabled(True)
        device = self.device_combo.currentText().strip()
        requested_compute = self._resolved_compute_type(device)
        compute = self._resolved_realtimestt_compute_type(device)
        lang = self.language_edit.text().strip() or ""
        prompt = self.prompt_box.toPlainText().strip() or None
        if compute != requested_compute:
            self._log(
                "[WARN] Auto mode is forcing "
                f"compute_type={compute} instead of {requested_compute} for stability."
            )
        cfg = {
            "language": lang,
            "compute_type": compute,
            "beam_size": int(self.beam_size.value()),
            "temperature": float(self.temperature.value()),
            "initial_prompt": prompt,
            "mic_gain": float(self.mic_gain.value()),
            "ensure_sentence_starting_uppercase": bool(self.ensure_uppercase.isChecked()),
            "ensure_sentence_ends_with_period": bool(self.ensure_period.isChecked()),
            "silero_deactivity_detection": bool(self.use_silero.isChecked()),
            "webrtc_sensitivity": int(self.webrtc_sensitivity.value()),
            "rms_threshold": int(self.rms_threshold.value()),
            "post_speech_silence_duration": float(self.silence_sec.value()),
            "min_length_of_recording": float(self.min_recording.value()),
            "pre_recording_buffer_duration": 0.6,
            "speech_hold_duration": 0.5,
        }
        self.auto_thread = RecorderThread(
            model=self.model_path.text().strip(),
            device=device,
            config=cfg,
            start_muted=bool(self.btn_mute.isChecked()),
            input_device_index=self.selected_input_device_index(),
        )
        self.auto_thread.new_text.connect(self.on_new_text)
        self.auto_thread.engine_changed.connect(self.on_engine_change)
        self.auto_thread.stage_changed.connect(self.on_stage_change)
        self.auto_thread.error.connect(self.on_thread_error)
        self.auto_thread.log.connect(self._log)
        self.auto_thread.finished.connect(self.on_auto_thread_finished)
        self.auto_thread.start()
        self._update_action_buttons()
        self._log(f"[INFO] Auto mode started. device={device}, compute_type={compute}, lang={lang or 'auto'}")

    def start_manual_recording(self):
        if self._is_manual_running():
            return
        self.save_user_settings()
        self.set_controls_enabled(False)
        self.btn_toggle.setEnabled(False)
        self.btn_mute.setEnabled(False)
        device = self.device_combo.currentText().strip()
        compute = self._resolved_compute_type(device)
        prompt = self.prompt_box.toPlainText().strip() or None
        self.manual_thread = ManualRecorderThread(
            model=self.model_path.text().strip(),
            device=device,
            compute_type=compute,
            language=self.language_edit.text().strip(),
            beam_size=int(self.beam_size.value()),
            temperature=float(self.temperature.value()),
            initial_prompt=prompt,
            mic_gain=float(self.mic_gain.value()),
            partial_enabled=bool(self._manual_partial_enabled),
            partial_interval_ms=int(self._manual_partial_interval_ms),
            input_device_index=self.selected_input_device_index(),
        )
        self.manual_thread.final_text.connect(self.on_new_text)
        self.manual_thread.engine_changed.connect(self.on_engine_change)
        self.manual_thread.stage_changed.connect(self.on_stage_change)
        self.manual_thread.error.connect(self.on_thread_error)
        self.manual_thread.log.connect(self._log)
        self.manual_thread.finished.connect(self.on_manual_thread_finished)
        self.manual_thread.start()
        self._update_action_buttons()
        self._log(
            "[INFO] Manual mode started. "
            f"device={device}, compute_type={compute}, mic_gain={self.mic_gain.value():.1f}x"
        )

    def _reset_stopped_ui(self):
        self.btn_toggle.blockSignals(True)
        self.btn_toggle.setChecked(False)
        self.btn_toggle.blockSignals(False)
        self.btn_toggle.setText("Start")
        self.btn_manual.blockSignals(True)
        self.btn_manual.setChecked(False)
        self.btn_manual.blockSignals(False)
        self.btn_manual.setText("Manual Rec")
        self.set_controls_enabled(True)
        self.btn_mute.setEnabled(True)
        self._set_engine_led(False)
        self._set_stage_ui("STOPPED")
        self._update_action_buttons()

    def stop_recording(self, reason: str = "user requested stop", wait_ms: int = 5000):
        if not self.auto_thread:
            self._update_action_buttons()
            return
        thread = self.auto_thread
        self._log(f"[INFO] Stopping auto mode ({reason})")
        thread.stop(reason)
        self.btn_toggle.blockSignals(True)
        self.btn_toggle.setChecked(False)
        self.btn_toggle.blockSignals(False)
        self.btn_toggle.setText("Stopping...")
        self.btn_toggle.setEnabled(False)
        self._set_stage_ui("STOPPING")

    def stop_manual_recording(self, wait_ms: int = 30000):
        if not self.manual_thread:
            self._update_action_buttons()
            return
        thread = self.manual_thread
        self._log("[INFO] Stop requested for manual recording")
        thread.stop()
        self.btn_manual.blockSignals(True)
        self.btn_manual.setChecked(False)
        self.btn_manual.blockSignals(False)
        self.btn_manual.setText("Processing...")
        self.btn_manual.setEnabled(False)
        self._set_stage_ui("STOPPING")

    def on_mute_toggled(self, checked: bool):
        if self._is_manual_running():
            self.btn_mute.blockSignals(True)
            self.btn_mute.setChecked(False)
            self.btn_mute.blockSignals(False)
            self._log("[INFO] Mute is disabled in manual mode.")
            return
        self._schedule_save()
        if self.auto_thread and self.auto_thread.isRunning():
            self.auto_thread.set_muted(checked)
        if checked:
            self._set_stage_ui("MUTED")
        else:
            self._set_stage_ui("LISTENING" if self._is_auto_running() else "STOPPED")
        self._log("[INFO] Mic muted" if checked else "[INFO] Mic unmuted")

    def on_engine_change(self, running: bool):
        self._set_engine_led(running)

    def on_stage_change(self, stage: str):
        if self.btn_mute.isChecked() and stage not in {"STOPPED", "MANUAL_RECORDING", "MANUAL_PROCESSING"}:
            self._set_stage_ui("MUTED")
            return
        self._set_stage_ui(stage)

    def on_thread_error(self, err: str):
        self._log("[ERROR]\n" + err)
        QMessageBox.critical(self, "Recorder Error", err)

    def on_auto_thread_finished(self):
        self.auto_thread = None
        if not self._is_manual_running():
            self._reset_stopped_ui()
        else:
            self._update_action_buttons()

    def on_manual_thread_finished(self):
        self.manual_thread = None
        if not self._is_auto_running():
            self._reset_stopped_ui()
        else:
            self._update_action_buttons()

    def _history_mode(self) -> str:
        return "auto" if self.btn_history_mode.isChecked() else "manual"

    def _set_history_mode(self, mode: str):
        is_auto = str(mode or "manual").strip().lower() == "auto"
        self.btn_history_mode.blockSignals(True)
        self.btn_history_mode.setChecked(is_auto)
        self.btn_history_mode.blockSignals(False)
        self._refresh_history_mode_button()

    def _refresh_history_mode_button(self):
        is_auto = self.btn_history_mode.isChecked()
        if is_auto:
            self.btn_history_mode.setText("Auto Mode")
            self.btn_history_mode.setToolTip(
                "Auto Mode: each completed transcript is added to history automatically."
            )
        else:
            self.btn_history_mode.setText("Manual Mode")
            self.btn_history_mode.setToolTip(
                "Manual Mode: transcript stays here until you press Copy Now."
            )

    def on_history_mode_toggled(self, checked: bool):
        self._refresh_history_mode_button()
        if checked:
            self._manual_text_buffer = ""
        else:
            current_text = self.current_text.toPlainText().strip()
            self._manual_text_buffer = current_text
            self._pending_history_text = current_text
        mode_name = "auto" if checked else "manual"
        self._log(f"[INFO] History mode set to {mode_name}.")

    def _append_history_item(self, text: str):
        if not text.strip():
            return
        item_label = text if len(text) <= 160 else text[:160] + "..."
        item = QListWidgetItem(item_label)
        item.setData(Qt.ItemDataRole.UserRole, text)
        self.history_list.insertItem(0, item)
        while self.history_list.count() > int(self.history_limit.value()):
            self.history_list.takeItem(self.history_list.count() - 1)

    def on_manual_partial_text(self, text: str):
        if text.strip():
            self.current_text.setPlainText(MANUAL_PARTIAL_PREFIX + text.strip())

    def on_new_text(self, text: str):
        if not text.strip():
            return
        fixed = finalize_output_text(
            text.strip(),
            rewrite_rules=self._rewrite_rules,
            ensure_uppercase=bool(self.ensure_uppercase.isChecked()),
            ensure_period=bool(self.ensure_period.isChecked()),
        )
        if not fixed:
            return
        if self._history_mode() == "manual":
            combined_text = f"{self._manual_text_buffer}\n{fixed}" if self._manual_text_buffer else fixed
            self._manual_text_buffer = combined_text
            self.last_text = fixed
            self._pending_history_text = combined_text
            self.current_text.setPlainText(combined_text)
        else:
            self._manual_text_buffer = ""
            self.last_text = fixed
            self._pending_history_text = fixed
            self.current_text.setPlainText(self.last_text)
            self._append_history_item(self.last_text)
            self._pending_history_text = ""
        if self.btn_auto_copy.isChecked():
            try:
                pyperclip.copy(fixed if self._history_mode() == "manual" else self.last_text)
            except Exception as exc:
                self._log(f"[WARN] Auto-copy failed: {exc}")
        if self.btn_auto_paste.isChecked():
            self.auto_paste()

    def auto_paste(self):
        if not self.last_text.strip() or self.last_pasted_text == self.last_text:
            return
        try:
            pyperclip.copy(self.last_text)
            self.last_pasted_text = self.last_text
            QTimer.singleShot(80, lambda: pyautogui.hotkey(*paste_hotkey()))
        except Exception as exc:
            self._log(f"[WARN] Paste failed: {exc}")

    def copy_current_text(self):
        text = self.current_text.toPlainText()
        if not text.strip():
            self._log("[INFO] Nothing to copy.")
            return
        try:
            pyperclip.copy(text)
            if self._history_mode() == "manual":
                history_text = self._pending_history_text or self._manual_text_buffer or text.strip()
                self._append_history_item(history_text)
                self._manual_text_buffer = ""
                self._pending_history_text = ""
                self.last_text = ""
                self.last_pasted_text = ""
                self.current_text.clear()
            self.btn_copy_now.setText("Copied")
            self.btn_copy_now.setEnabled(False)
            QTimer.singleShot(650, self._restore_copy_btn)
        except Exception as exc:
            self._log(f"[WARN] Copy failed: {exc}")

    def _restore_copy_btn(self):
        self.btn_copy_now.setText("Copy Now")
        self.btn_copy_now.setEnabled(True)

    def on_history_click(self, item: QListWidgetItem):
        full = item.data(Qt.ItemDataRole.UserRole) or item.text()
        dialog = QDialog(self)
        dialog.setWindowTitle("Full Transcript")
        layout = QVBoxLayout(dialog)
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setPlainText(full or "")
        layout.addWidget(box)
        dialog.resize(800, 460)
        dialog.exec()

    def clear_history(self):
        self.history_list.clear()
        self._log("[INFO] History cleared.")

    def _log(self, msg: str):
        entry = str(msg or "").strip()
        if not entry:
            return
        self._log_entries.append(entry)
        while len(self._log_entries) > SYSTEM_LOG_ENTRY_LIMIT:
            self._log_entries.pop(0)
        self.log.setPlainText("\n\n".join(self._log_entries))
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log.setTextCursor(cursor)

    def _set_engine_led(self, running: bool):
        color = "#1f9d55" if running else "#c4c4c4"
        self.led_engine.setStyleSheet(
            f"background-color: {color}; border-radius: 9px; border: 1px solid #cfcfcf;"
        )

    def _set_stage_ui(self, stage: str):
        mapping = {
            "STOPPED": ("Stopped", "#bdbdbd", "#f3f3f3", "#5e5e5e"),
            "MUTED": ("Muted", "#7a7a7a", "#efefef", "#5c5c5c"),
            "LISTENING": ("Listening", "#2563eb", "#dbeafe", "#1d4ed8"),
            "RECORDING": ("Recording", "#dc2626", "#fee2e2", "#b91c1c"),
            "PROCESSING": ("Processing", "#d97706", "#ffedd5", "#b45309"),
            "STOPPING": ("Stopping", "#7c3aed", "#ede9fe", "#6d28d9"),
            "MANUAL_RECORDING": ("Manual Recording", "#0f766e", "#ccfbf1", "#115e59"),
            "MANUAL_PROCESSING": ("Manual Processing", "#c2410c", "#ffedd5", "#9a3412"),
        }
        text, led_color, pill_color, text_color = mapping.get(stage, (stage, "#b0b0b0", "#f2f2f2", "#4f4f4f"))
        self.lbl_stage.setText(text)
        self.lbl_stage.setStyleSheet(
            f"color: {text_color}; font-size: 13px; font-weight: 700; "
            f"padding: 8px 14px; border-radius: 14px; background-color: {pill_color}; border: 1px solid {led_color};"
        )
        self.led_stage.setStyleSheet(
            f"background-color: {led_color}; border-radius: 9px; border: 1px solid #cfcfcf;"
        )

    def closeEvent(self, event):
        self.save_user_settings()
        self._log("[INFO] Window close requested")
        if self._is_auto_running() or self._is_manual_running():
            self.stop_recording(reason="window close", wait_ms=5000)
            self.stop_manual_recording(wait_ms=30000)
            self._log("[WARN] Recorder still stopping; close cancelled.")
            event.ignore()
            return
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app_font = QFont("Segoe UI")
    app_font.setFamilies(["Segoe UI", "Microsoft JhengHei UI", "Microsoft YaHei UI", "Arial"])
    app_font.setPointSizeF(10.0)
    app.setFont(app_font)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
