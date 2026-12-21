"""JARVIS 听觉模块入口，提供 build_hearing(config) -> Hearing。"""

from __future__ import annotations

import os
import sys

from jarvis_app.hearing import ASR, AudioUnavailable, Cancelled, Hearing, Recorder, TTS

from .asr import VoskASR, WindowsSpeechASR
from .piper_tts import PiperSpeechTTS
from .recorder import SoundDeviceRecorder
from .tts import WindowsSpeechTTS
from .vad import VADConfig
from .whisper_asr import WhisperASR


def _get_float(config: dict[str, str], key: str, default: float) -> float:
    raw = config.get(key) or os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int(config: dict[str, str], key: str, default: int) -> int:
    raw = config.get(key) or os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_str(config: dict[str, str], key: str, default: str = "") -> str:
    return (config.get(key) or os.environ.get(key) or default).strip()


def _is_disabled(value: str) -> bool:
    return value.lower() in {"0", "false", "off", "none", "disabled"}


def build_hearing(config: dict[str, str]) -> Hearing:
    """按配置构建听觉组件；缺依赖或模型时仅禁用对应能力。"""
    recorder: Recorder | None = None
    try:
        vad_cfg = VADConfig(
            start_timeout_s=_get_float(config, "JARVIS_VAD_START_TIMEOUT_S", 5.0),
            pre_roll_s=_get_float(config, "JARVIS_VAD_PRE_ROLL_S", 0.3),
            silence_timeout_s=_get_float(config, "JARVIS_VAD_SILENCE_TIMEOUT_S", 1.0),
            max_duration_s=_get_float(config, "JARVIS_VAD_MAX_DURATION_S", 15.0),
            rms_threshold=_get_int(config, "JARVIS_VAD_RMS_THRESHOLD", 450),
        )
        rec_candidate = SoundDeviceRecorder(vad_config=vad_cfg)
        if rec_candidate.available:
            recorder = rec_candidate
    except ValueError:
        pass

    asr: ASR | None = None
    asr_backend = _get_str(config, "JARVIS_ASR", "windows").lower()
    vosk_model = _get_str(config, "JARVIS_VOSK_MODEL") or _get_str(config, "JARVIS_VOSK_MODEL_PATH")
    whisper_model = _get_str(config, "JARVIS_WHISPER_MODEL")
    if not _is_disabled(asr_backend):
        if asr_backend in {"auto", "whisper"} and whisper_model:
            try:
                asr = WhisperASR(whisper_model, _get_str(config, "JARVIS_LANGUAGE", "zh-CN"))
            except AudioUnavailable:
                asr = None
        if asr is None and asr_backend in {"auto", "vosk"} and vosk_model:
            try:
                asr = VoskASR(vosk_model)
            except AudioUnavailable:
                asr = None
        if asr is None and asr_backend in {"auto", "windows"} and sys.platform == "win32":
            try:
                asr = WindowsSpeechASR(
                    culture=_get_str(config, "JARVIS_LANGUAGE", "zh-CN"),
                    timeout_s=_get_float(config, "JARVIS_ASR_TIMEOUT_S", 15.0),
                )
            except AudioUnavailable:
                asr = None

    tts: TTS | None = None
    tts_backend = _get_str(config, "JARVIS_TTS", "windows").lower()
    piper_model = _get_str(config, "JARVIS_PIPER_MODEL")
    if tts_backend in {"piper", "auto"} and piper_model:
        try:
            tts = PiperSpeechTTS(piper_model, _get_float(config, "JARVIS_TTS_TIMEOUT_S", 30.0))
        except AudioUnavailable:
            tts = None
    if tts is None and tts_backend in {"windows", "auto"} and sys.platform == "win32":
        try:
            tts = WindowsSpeechTTS(
                voice=_get_str(config, "JARVIS_TTS_VOICE"),
                rate=_get_int(config, "JARVIS_TTS_RATE", 0),
                timeout_s=_get_float(config, "JARVIS_TTS_TIMEOUT_S", 30.0),
                culture=_get_str(config, "JARVIS_LANGUAGE", "zh-CN"),
            )
        except AudioUnavailable:
            tts = None

    return Hearing(recorder=recorder, asr=asr, tts=tts)


__all__ = [
    "Cancelled",
    "SoundDeviceRecorder",
    "VADConfig",
    "VoskASR",
    "WindowsSpeechASR",
    "WindowsSpeechTTS",
    "build_hearing",
]
