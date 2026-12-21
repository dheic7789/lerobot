"""基于 sounddevice 的本地麦克风枚举与 VAD 录音实现。"""

from __future__ import annotations

import queue
from threading import Event
import time
from typing import Any

from jarvis_app.hearing import AudioClip, AudioUnavailable, Cancelled, InputDevice, check_cancel

from .vad import VADConfig, collect_speech_clip

try:
    import sounddevice as _sd
except Exception:  # pragma: no cover - 缺依赖时允许优雅降级
    _sd = None


class SoundDeviceRecorder:
    """使用 sounddevice 录制 16 kHz 单声道 PCM16 小端音频。"""

    def __init__(self, vad_config: VADConfig | None = None, sd_module: Any | None = None) -> None:
        self._vad = vad_config or VADConfig()
        self._sd = sd_module if sd_module is not None else _sd
        self.last_overflow_count: int = 0

    @property
    def available(self) -> bool:
        return self._sd is not None

    def devices(self) -> list[InputDevice]:
        if self._sd is None:
            return []
        try:
            raw_devices = self._sd.query_devices()
            default_in = None
            default_pair = getattr(self._sd.default, "device", None)
            if isinstance(default_pair, int):
                default_in = default_pair
            elif default_pair is not None:
                default_in = default_pair[0]
        except Exception:
            return []

        result: list[InputDevice] = []
        for idx, info in enumerate(raw_devices):
            try:
                max_in = int(info.get("max_input_channels", 0))
            except Exception:
                max_in = 0
            if max_in <= 0:
                continue
            name = str(info.get("name", f"Input {idx}")).strip() or f"Input {idx}"
            result.append(
                InputDevice(
                    id=str(idx),
                    label=name,
                    is_default=(idx == default_in),
                )
            )
        return result

    def record(self, device_id: str | None, cancel: Event) -> AudioClip:
        check_cancel(cancel)
        if self._sd is None:
            raise AudioUnavailable("sounddevice 未安装或不可用")

        devices = self.devices()
        if not devices:
            raise AudioUnavailable("未检测到可用麦克风输入设备")

        selected_idx: int | None = None
        if device_id is not None:
            valid_ids = {d.id for d in devices}
            if device_id not in valid_ids:
                raise AudioUnavailable("指定的输入设备不存在")
            selected_idx = int(device_id)

        audio_queue: queue.Queue[tuple[bytes, bool]] = queue.Queue(maxsize=256)

        def _callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info
            overflowed = bool(getattr(status, "input_overflow", False))
            raw = bytes(indata)
            try:
                audio_queue.put_nowait((raw, overflowed))
            except queue.Full:
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    audio_queue.put_nowait((raw, True))
                except queue.Full:
                    pass

        def _chunk_stream():
            first_chunk = True
            deadline = time.monotonic() + self._vad.start_timeout_s
            while True:
                check_cancel(cancel)
                try:
                    chunk = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        message = "麦克风没有返回音频" if first_chunk else "麦克风已停止返回音频"
                        raise AudioUnavailable(message)
                else:
                    first_chunk = False
                    deadline = time.monotonic() + 1.0
                    yield chunk

        try:
            with self._sd.RawInputStream(
                samplerate=self._vad.sample_rate_hz,
                channels=self._vad.channels,
                dtype="int16",
                blocksize=self._vad.chunk_frames,
                device=selected_idx,
                callback=_callback,
            ):
                clip, overflows = collect_speech_clip(
                    _chunk_stream(),
                    cancel=cancel,
                    config=self._vad,
                )
                self.last_overflow_count = overflows
                return clip
        except (Cancelled, AudioUnavailable):
            raise
        except Exception as exc:
            raise AudioUnavailable("录音失败，请确认设备支持 16 kHz 单声道输入") from exc
