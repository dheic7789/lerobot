"""听觉接口。听觉实现从此接口接入应用。"""

from dataclasses import dataclass
from threading import Event
from typing import Callable, Protocol

from .robot import Cancelled, check_cancel


class AudioUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class InputDevice:
    id: str
    label: str
    is_default: bool = False


@dataclass(frozen=True)
class AudioClip:
    pcm16_le: bytes
    sample_rate_hz: int = 16000
    channels: int = 1


class Recorder(Protocol):
    def devices(self) -> list[InputDevice]: ...
    def record(self, device_id: str | None, cancel: Event) -> AudioClip: ...


class ASR(Protocol):
    def transcribe(self, clip: AudioClip, cancel: Event) -> str: ...


class TTS(Protocol):
    def speak(self, text: str, cancel: Event) -> None: ...


class RealtimeConversation(Protocol):
    def run(self, device_id: str | None, cancel: Event) -> None: ...


class SoundClassifier(Protocol):
    def classify(self, clip: AudioClip) -> list[tuple[str, float]]: ...


class WakeWordDetector(Protocol):
    def detected(self, clip: AudioClip) -> bool: ...


class MultimodalAudioModel(Protocol):
    def respond(self, clip: AudioClip, prompt: str, cancel: Event) -> str: ...


@dataclass(frozen=True)
class Hearing:
    recorder: Recorder | None = None
    asr: ASR | None = None
    tts: TTS | None = None

    def recognize(self, device_id, cancel, *, on_recognition_start: Callable[[], None] | None = None):
        if self.recorder is None or self.asr is None:
            raise AudioUnavailable("录音或语音识别后端不可用")
        check_cancel(cancel)
        clip = self.recorder.record(device_id, cancel)
        check_cancel(cancel)
        if on_recognition_start is not None:
            on_recognition_start()
        return self.asr.transcribe(clip, cancel).strip()


def load_hearing(config: dict[str, str]) -> Hearing:
    try:
        from .audio import build_hearing
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.audio":
            raise
        return Hearing()
    return build_hearing(config)
