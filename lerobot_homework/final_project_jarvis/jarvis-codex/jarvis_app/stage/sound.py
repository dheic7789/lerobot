"""Local piano including high C. No recording or system volume changes."""

import io
import sys
import tempfile
import wave
from array import array
from functools import lru_cache
from math import exp, pi, sin, tanh
from pathlib import Path
from threading import Event

from ..robot import check_cancel
from .music import Score

RATE = 22050
FREQUENCIES = (261.6256, 293.6648, 329.6276, 349.2282, 391.9954, 440.0, 493.8833, 523.2511)


@lru_cache(maxsize=64)
def _tone(key, samples, soft):
    """Velocity-shaped hammer transient, detuned strings and a damped release."""
    omega = 2 * pi * FREQUENCIES[key - 1]
    hold = samples / RATE
    tail = 0.18
    data = array("f")
    for i in range(samples + round(tail * RATE)):
        t = i / RATE
        phase = omega * t
        amplitude = min(1.0, t / 0.006) * exp(-(2.0 + 0.07 * key) * t)
        if t > hold:
            amplitude *= exp(-26 * (t - hold)) * max(0.0, 1 - (t - hold) / tail)
        fundamental = 0.68 * sin(phase) + 0.32 * sin(phase * 1.0014)
        harmonics = (
            (0.22 if soft else 0.34) * sin(phase * 2.0009) * exp(-1.6 * t)
            + 0.155 * sin(phase * 3.004) * exp(-3 * t)
            + 0.092 * sin(phase * 4.009) * exp(-6 * t)
            + 0.10 * sin(phase * 6.013) * exp(-28 * t)
        )
        data.append(amplitude * (fundamental + harmonics))
    return data


def render(score: Score, cancel=None):
    """Return mono PCM WAV data. Tone timing is an audition, never an actuator deadline."""
    cancel = cancel or Event()
    check_cancel(cancel)
    pcm = array("h")
    carry = array("f")
    beat = 0
    soft = score.style == "轻柔"
    for i, (key, length) in enumerate(zip(score.keys, score.beats, strict=True)):
        check_cancel(cancel)
        beat += length
        count = round(beat * 60 * RATE / score.bpm) - len(pcm)
        tone = _tone(key, count, soft)
        gain = (0.64 if soft else 0.80) * (1.08 if i % 4 == 0 else 0.94)
        for j in range(count):
            value = tone[j] * gain + (carry[j] if j < len(carry) else 0)
            pcm.append(int(28700 * tanh(value)))
        carry = array("f", (gain * x for x in tone[count:]))
    pcm.extend(int(28700 * tanh(value)) for value in carry)
    check_cancel(cancel)
    if sys.byteorder != "little":
        pcm.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(pcm.tobytes())
    return buffer.getvalue()


def export(path: Path, score):
    data = render(score)
    with path.open("xb") as output:
        output.write(data)


class Audition:
    """Own only this short-lived, synthesized rehearsal clip. Never change system volume."""

    def __init__(self):
        self._path = None
        self._playing = False
        self._player = None

    def prepare(self, score, cancel):
        if sys.platform != "win32":
            raise OSError("当前平台请使用导出试听。")
        import winsound

        self._player = winsound
        raw = render(score, cancel)
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="jarvis-score-", suffix=".wav", delete=False
        ) as stream:
            self._path = Path(stream.name)
            stream.write(raw)

    def begin(self):
        if self._path and self._player:
            player = self._player
            player.PlaySound(str(self._path), player.SND_FILENAME | player.SND_ASYNC | player.SND_NODEFAULT)
            self._playing = True

    def close(self):
        if self._playing:
            self._player.PlaySound(None, 0)
            self._playing = False
        if self._path:
            self._path.unlink(missing_ok=True)
            self._path = None
