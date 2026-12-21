"""Replaceable local ASR backends."""

import base64
import io
import json
from pathlib import Path
import re
import sys
from threading import Event
from typing import Any
import wave

from jarvis_app.hearing import AudioClip, AudioUnavailable, check_cancel

from .windows import run_speech

try:
    import vosk as _vosk
except (ImportError, OSError):
    _vosk = None


class VoskASR:
    def __init__(self, model_path: str | Path, vosk_module: Any | None = None) -> None:
        self._vosk = vosk_module if vosk_module is not None else _vosk
        self._model_path = Path(model_path)
        self._model = None
        if self._vosk is None:
            raise AudioUnavailable("vosk 未安装")
        if not self._model_path.is_dir():
            raise AudioUnavailable("Vosk 模型目录不存在")

    def transcribe(self, clip: AudioClip, cancel: Event) -> str:
        check_cancel(cancel)
        if not clip.pcm16_le:
            return ""
        if clip.channels != 1 or len(clip.pcm16_le) % 2:
            raise AudioUnavailable("ASR 仅支持完整的单声道 PCM16 输入")
        try:
            if self._model is None:
                if hasattr(self._vosk, "SetLogLevel"):
                    self._vosk.SetLogLevel(-1)
                self._model = self._vosk.Model(str(self._model_path))
            check_cancel(cancel)
            recognizer = self._vosk.KaldiRecognizer(self._model, float(clip.sample_rate_hz))
            segments = []
            for offset in range(0, len(clip.pcm16_le), 4000):
                check_cancel(cancel)
                if recognizer.AcceptWaveform(clip.pcm16_le[offset:offset + 4000]):
                    segments.append(self._text(recognizer.Result()))
            check_cancel(cancel)
            segments.append(self._text(recognizer.FinalResult()))
            text = " ".join(filter(None, segments))
            return re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        except (OSError, RuntimeError, ValueError, AttributeError) as error:
            check_cancel(cancel)
            raise AudioUnavailable("无法用 Vosk 模型完成转写") from error

    @staticmethod
    def _text(result: str) -> str:
        return str(json.loads(result or "{}").get("text", "")).strip()


class WindowsSpeechASR:
    def __init__(self, culture: str = "", timeout_s: float = 15.0) -> None:
        if sys.platform != "win32":
            raise AudioUnavailable("WindowsSpeechASR 需要 Windows")
        self._culture = culture
        self._timeout = min(60.0, max(2.0, timeout_s))

    def transcribe(self, clip: AudioClip, cancel: Event) -> str:
        check_cancel(cancel)
        if not clip.pcm16_le:
            return ""
        if clip.channels != 1 or len(clip.pcm16_le) % 2:
            raise AudioUnavailable("ASR 仅支持完整的单声道 PCM16 输入")
        script = (
            "if ($env:JARVIS_ASR_CULTURE) { "
            "  $culture = [Globalization.CultureInfo]::GetCultureInfo($env:JARVIS_ASR_CULTURE); "
            "  $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new($culture); "
            "} else { $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new() }; "
            "try { "
            "  $engine.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new()); "
            "  $wav = [IO.MemoryStream]::new([Convert]::FromBase64String([Console]::In.ReadToEnd())); "
            "  try { "
            "    $engine.SetInputToWaveStream($wav); "
            "    while ($null -ne ($result = $engine.Recognize())) { [Console]::WriteLine($result.Text) }; "
            "  } finally { $wav.Dispose() }; "
            "} finally { $engine.Dispose() }"
        )
        try:
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as stream:
                stream.setnchannels(clip.channels)
                stream.setsampwidth(2)
                stream.setframerate(clip.sample_rate_hz)
                stream.writeframes(clip.pcm16_le)
            text = run_speech(
                script, {"JARVIS_ASR_CULTURE": self._culture},
                base64.b64encode(buffer.getvalue()).decode("ascii"), cancel, self._timeout,
            )
        except (OSError, wave.Error):
            raise AudioUnavailable("无法准备本地语音识别输入") from None
        return " ".join(line.strip() for line in text.splitlines() if line.strip())
