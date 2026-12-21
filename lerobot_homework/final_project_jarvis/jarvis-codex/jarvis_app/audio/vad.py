"""16 kHz 单声道 PCM16 小端音频的 VAD 切分与缓冲逻辑。"""

from __future__ import annotations

import array
from collections import deque
from dataclasses import dataclass
import math
import sys
from threading import Event
from typing import Iterable

from jarvis_app.hearing import AudioClip, AudioUnavailable, check_cancel

SAMPLE_RATE_HZ = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2


@dataclass(frozen=True)
class VADConfig:
    sample_rate_hz: int = SAMPLE_RATE_HZ
    channels: int = CHANNELS
    chunk_ms: int = 30
    start_timeout_s: float = 5.0
    pre_roll_s: float = 0.3
    silence_timeout_s: float = 1.0
    max_duration_s: float = 15.0
    rms_threshold: int = 450
    max_overflows: int = 0

    def __post_init__(self):
        if (self.sample_rate_hz, self.channels) != (SAMPLE_RATE_HZ, CHANNELS):
            raise ValueError("VAD 需要 16 kHz 单声道 PCM16")
        durations = (self.start_timeout_s, self.silence_timeout_s, self.max_duration_s)
        if not all(math.isfinite(value) and 0 < value <= 60 for value in durations):
            raise ValueError("VAD 等待和录音时长必须在 0–60 秒内")
        if not 0 <= self.pre_roll_s < self.max_duration_s:
            raise ValueError("VAD 预录时长必须小于录音时长上限")
        if not 1 <= self.chunk_ms <= 100 or not 0 < self.rms_threshold <= 32768:
            raise ValueError("VAD 音频块或能量阈值无效")

    @property
    def chunk_frames(self) -> int:
        return max(1, int(self.sample_rate_hz * self.chunk_ms / 1000))

    @property
    def chunk_bytes(self) -> int:
        return self.chunk_frames * self.channels * SAMPLE_WIDTH_BYTES


def pcm16_le_rms(pcm16_le: bytes) -> float:
    """计算小端有符号 16 位 PCM 的 RMS 能量。"""
    usable = len(pcm16_le) - (len(pcm16_le) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm16_le[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def collect_speech_clip(
    chunks: Iterable[tuple[bytes, bool]],
    cancel: Event,
    config: VADConfig | None = None,
) -> tuple[AudioClip, int]:
    """从连续音频块中按 VAD 规则提取单段语音。

    Args:
        chunks: 产出 (pcm16_le_bytes, overflowed) 的迭代器。
        cancel: 中止事件。
        config: VAD 参数配置。

    Returns:
        (AudioClip, overflow_count)
    """
    cfg = config or VADConfig()
    pre_roll_chunks = math.ceil(cfg.pre_roll_s * 1000.0 / cfg.chunk_ms)
    pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
    collected = bytearray()
    overflow_count = 0
    elapsed_bytes = 0
    silence_bytes = 0
    bytes_per_second = cfg.sample_rate_hz * SAMPLE_WIDTH_BYTES
    max_bytes = max(2, int(cfg.max_duration_s * cfg.sample_rate_hz) * SAMPLE_WIDTH_BYTES)

    for data, overflowed in chunks:
        check_cancel(cancel)

        if overflowed:
            overflow_count += 1
            if overflow_count > cfg.max_overflows:
                raise AudioUnavailable(f"音频输入持续溢出（{overflow_count} 次）")

        if not data:
            continue
        if len(data) % SAMPLE_WIDTH_BYTES:
            raise AudioUnavailable("麦克风返回了不完整的 PCM16 样本")
        is_speech = pcm16_le_rms(data) >= cfg.rms_threshold
        if not collected:
            if not is_speech:
                pre_roll.append(data)
                elapsed_bytes += len(data)
                if elapsed_bytes < cfg.start_timeout_s * bytes_per_second:
                    continue
                raise AudioUnavailable("等待语音开始超时")
            pre_roll_limit = max(0, max_bytes - len(data))
            if pre_roll_limit:
                collected.extend(b"".join(pre_roll)[-pre_roll_limit:])
        collected.extend(data[:max_bytes - len(collected)])
        silence_bytes = 0 if is_speech else silence_bytes + len(data)
        if len(collected) >= max_bytes or silence_bytes >= cfg.silence_timeout_s * bytes_per_second:
            break

    check_cancel(cancel)
    if not collected:
        raise AudioUnavailable("未检测到有效语音输入")

    return AudioClip(
        pcm16_le=bytes(collected),
        sample_rate_hz=cfg.sample_rate_hz,
        channels=cfg.channels,
    ), overflow_count
