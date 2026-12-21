"""Optional local, open-vocabulary Whisper recognition."""

from importlib.util import find_spec
from pathlib import Path

from jarvis_app.hearing import AudioUnavailable, check_cancel


class WhisperASR:
    ZH_HOTWORDS = "机械臂 向左动 向右动 左边 右边 回到原位 查看状态"

    def __init__(self, model_path, language="zh"):
        self.model_path = Path(model_path)
        if not all((self.model_path / name).is_file()
                   for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")):
            raise AudioUnavailable("缺少 Whisper 本地模型文件")
        if find_spec("faster_whisper") is None:
            raise AudioUnavailable("未安装可选的 faster-whisper 依赖")
        self.language = language.split("-")[0].lower()
        self._model = None

    def transcribe(self, clip, cancel):
        check_cancel(cancel)
        if not clip.pcm16_le:
            return ""
        if clip.channels != 1 or clip.sample_rate_hz != 16000 or len(clip.pcm16_le) % 2:
            raise AudioUnavailable("Whisper 需要完整的 16 kHz 单声道 PCM16 输入")
        try:
            import numpy as np

            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    str(self.model_path), device="cpu", compute_type="int8", cpu_threads=4,
                    local_files_only=True,
                )
            check_cancel(cancel)
            samples = np.frombuffer(clip.pcm16_le, dtype="<i2").astype(np.float32) / 32768
            segments, _ = self._model.transcribe(
                samples, language=self.language, task="transcribe", beam_size=3,
                temperature=0.0, condition_on_previous_text=False, vad_filter=True,
                hotwords=self.ZH_HOTWORDS if self.language == "zh" else None,
            )
            parts = []
            for segment in segments:
                check_cancel(cancel)
                parts.append(segment.text.strip())
            check_cancel(cancel)
            return " ".join(filter(None, parts))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            check_cancel(cancel)
            raise AudioUnavailable("无法用离线 Whisper 完成转写") from error
