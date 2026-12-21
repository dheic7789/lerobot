"""Local Windows text to speech."""

import sys
from threading import Event

from jarvis_app.hearing import AudioUnavailable, check_cancel

from .windows import run_speech


class WindowsSpeechTTS:
    def __init__(
        self, voice: str = "", rate: int = 0, timeout_s: float = 30.0, culture: str = "",
    ) -> None:
        if sys.platform != "win32":
            raise AudioUnavailable("WindowsSpeechTTS 需要 Windows")
        self._voice = voice
        self._rate = max(-10, min(10, rate))
        self._timeout = min(90.0, max(2.0, timeout_s))
        self._culture = culture

    def speak(self, text: str, cancel: Event) -> None:
        check_cancel(cancel)
        if not text.strip():
            return
        script = (
            "$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new(); "
            "try { "
            "  $synth.Rate = [int]$env:JARVIS_TTS_RATE; "
            "  if ($env:JARVIS_TTS_VOICE) { $synth.SelectVoice($env:JARVIS_TTS_VOICE) } "
            "  elseif ($env:JARVIS_TTS_CULTURE) { "
            "    $voice = $synth.GetInstalledVoices() | Where-Object { "
            "      $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $env:JARVIS_TTS_CULTURE "
            "    } | Select-Object -First 1; "
            "    if (-not $voice) { throw 'Requested speech culture is unavailable' }; "
            "    $synth.SelectVoice($voice.VoiceInfo.Name) "
            "  }; "
            "  $synth.Speak([Console]::In.ReadToEnd()); "
            "} finally { $synth.Dispose() }"
        )
        run_speech(
            script,
            {"JARVIS_TTS_VOICE": self._voice, "JARVIS_TTS_RATE": str(self._rate),
             "JARVIS_TTS_CULTURE": self._culture},
            text, cancel, self._timeout,
        )
