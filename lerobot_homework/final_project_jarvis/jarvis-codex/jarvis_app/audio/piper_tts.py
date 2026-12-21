"""Optional offline Piper synthesis and Windows playback."""

from importlib.util import find_spec
import io
import os
from pathlib import Path
import sys
import wave

from jarvis_app.hearing import AudioUnavailable, check_cancel

from .process import run_text_process


def synthesize_wave(model_path, text):
    from piper import PiperVoice
    from piper.voice import ESPEAK_DATA_DIR

    # The Windows eSpeak wheel accepts an ASCII relative path in Chinese-named workspaces.
    data_dir = os.path.relpath(ESPEAK_DATA_DIR) if sys.platform == "win32" else ESPEAK_DATA_DIR
    voice = PiperVoice.load(model_path, espeak_data_dir=data_dir)
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        voice.synthesize_wav(text, output)
    return data.getvalue()


def play_from_stdin():
    import winsound

    text = sys.stdin.buffer.read().decode("utf-8")
    audio = synthesize_wave(sys.argv[1], text)
    winsound.PlaySound(audio, winsound.SND_MEMORY | winsound.SND_NODEFAULT)


class PiperSpeechTTS:
    def __init__(self, model_path, timeout_s=30.0):
        if sys.platform != "win32" or find_spec("piper") is None:
            raise AudioUnavailable("Piper 语音回复需要 Windows 和可选的 piper-tts 依赖")
        model = Path(model_path).resolve()
        if not model.is_file() or not model.with_suffix(model.suffix + ".json").is_file():
            raise AudioUnavailable("缺少 Piper 模型或配套 JSON 配置")
        self.model = model
        self.timeout = min(90.0, max(2.0, timeout_s))

    def speak(self, text, cancel):
        check_cancel(cancel)
        if not text.strip():
            return
        command = [
            sys.executable, "-B", "-c",
            "from jarvis_app.audio.piper_tts import play_from_stdin; play_from_stdin()",
            str(self.model),
        ]
        run_text_process(
            command, text.strip()[:1000], cancel, self.timeout, "Piper 本地语音播报",
            cwd=Path(__file__).resolve().parents[2],
        )
