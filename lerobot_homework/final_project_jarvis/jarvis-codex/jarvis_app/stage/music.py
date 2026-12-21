"""Seven-key phrases, generated locally. No arbitrary frequencies or control file paths."""

from dataclasses import dataclass, replace
from random import Random

# Opening and response use the same 1–7 keyboard as the existing course scores.
STAR = (1, 1, 5, 5, 6, 6, 5, 4, 4, 3, 3, 2, 2, 1)
BRIDGE = (5, 5, 4, 4, 3, 3, 2) * 2
STAR_BEATS = (1, 1, 1, 1, 1, 1, 2)
TEMPO = {"轻快": 112, "轻柔": 72, "明朗": 96, "神秘": 84, "忧郁": 68}
COLOR_KEYS = {"红": 1, "绿": 3, "蓝": 5}
MAX_NOTES = 42
MAX_ORIGINAL = 24


@dataclass(frozen=True)
class Score:
    name: str
    keys: tuple[int, ...]
    beats: tuple[float, ...]
    bpm: int
    style: str = "明朗"
    original: bool = False
    allowed: tuple[int, ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.keys, tuple)
            or not 1 <= len(self.keys) <= MAX_NOTES
            or any(type(k) is not int or not 1 <= k <= 7 for k in self.keys)
        ):
            raise ValueError("只能在七个琴键上演奏 1–42 个音。")
        if (
            not isinstance(self.beats, tuple)
            or len(self.beats) != len(self.keys)
            or any(type(b) not in (int, float) or b not in (0.5, 1, 1.5, 2) for b in self.beats)
        ):
            raise ValueError("节拍与琴键不匹配。")
        if self.style not in TEMPO or type(self.bpm) is not int or not 60 <= self.bpm <= 140:
            raise ValueError("未支持的曲风或速度。")
        if self.allowed and not set(self.keys).issubset(self.allowed):
            raise ValueError("乐谱含有指定范围之外的琴键。")

    @property
    def duration(self):
        return sum(self.beats) * 60 / self.bpm

    def restyle(self, style):
        return replace(self, style=style, bpm=TEMPO[style])

    def describe(self):
        if self.name == "任务单乐谱":
            return f"{self.name} · {len(self.keys)} 音 · 试听 {self.bpm} BPM"
        return f"{self.name} · {self.style} · {len(self.keys)} 音 · {self.bpm} BPM"


def standard(title, style="明朗"):
    if title in ("小星星", "小星星全曲"):
        full = title.endswith("全曲")
        return Score(
            title,
            STAR + BRIDGE + STAR if full else STAR,
            STAR_BEATS * (6 if full else 2),
            TEMPO[style],
            style,
        )
    if title == "欢乐颂":
        keys = (3, 3, 4, 5, 5, 4, 3, 2, 1, 1, 2, 3, 3, 2, 2)
        beats = (1,) * 12 + (1.5, 0.5, 2)
        return Score(title, keys, beats, TEMPO[style], style)
    if title == "音阶":
        return phrase((1, 2, 3, 4, 5, 6, 7), "音阶", style)
    raise ValueError("曲库中没有这首歌。")


def phrase(keys, title="指定简谱", style="明朗"):
    keys = tuple(keys)
    return Score(title, keys, (1,) * len(keys), TEMPO[style], style)


def _next(rng, previous, scale, bias):
    candidates = [k for k in scale if 0 < abs(k - previous) <= 3]
    if not candidates:
        candidates = [k for k in scale if k != previous]
    weights = [max(1, 5 - abs(k - previous)) * (3 if (k - previous) * bias > 0 else 1) for k in candidates]
    return rng.choices(candidates, weights=weights, k=1)[0]


def compose(rng: Random, count=12, style="明朗", motif=(), *, avoid=(), allowed=()):
    """Make a short question, a varied echo and a cadence. Explicit motifs stay intact."""
    if type(count) is not int or not 4 <= count <= MAX_ORIGINAL or style not in TEMPO:
        raise ValueError("原创旋律支持 4–24 个音。")
    motif = tuple(motif)
    if len(motif) > count - 2 or any(type(k) is not int or not 1 <= k <= 7 for k in motif):
        raise ValueError("开头要用 1–7 的键号，并为结尾留两个音。")
    if allowed and (
        not 3 <= len(allowed) <= 7
        or any(type(k) is not int or not 1 <= k <= 7 for k in allowed)
        or len(set(allowed)) != len(allowed)
        or not set(motif).issubset(allowed)
    ):
        raise ValueError("请指定 3–7 个不同的可用琴键，开头也要在其中。")
    allowed = tuple(sorted(allowed))
    scale = {
        "明朗": (1, 2, 3, 4, 5, 6),
        "轻快": (1, 2, 3, 5, 6, 7),
        "轻柔": (1, 2, 3, 5, 6),
        "神秘": (1, 2, 4, 5, 6, 7),
        "忧郁": (2, 3, 4, 5, 6, 7),
    }[style]
    rhythm = {
        "明朗": (1, 1, 0.5, 1.5),
        "轻快": (0.5, 0.5, 1, 1),
        "轻柔": (1.5, 0.5, 1, 1),
        "神秘": (1, 0.5, 0.5, 2),
        "忧郁": (1.5, 1, 0.5, 1),
    }[style]
    if allowed:
        scale = allowed
    tonic = 6 if style == "忧郁" and 6 in scale else scale[0]
    opening = (3, 6, 7) if style == "忧郁" else (2, 4, 6) if style == "神秘" else (1, 3, 5)
    if allowed:
        opening = allowed
    notes = list(motif) or [rng.choice(opening)]
    while len(notes) < count - 2:
        i = len(notes)
        if i >= 4 and i % 4 < 2 and abs(notes[-1] - notes[i - 4]) <= 3:
            notes.append(notes[i - 4])
        else:
            bias = (1 if i % 8 < 4 else -1) * (-1 if style == "忧郁" else 1)
            notes.append(_next(rng, notes[-1], scale, bias))
    cadence = (
        tuple(k for k in allowed if k != tonic) if allowed else (3, 5, 7) if style == "忧郁" else (2, 3, 5)
    )
    # Keep the final tonic, but make a requested change of ending audible.
    if len(avoid) >= 2:
        cadence = tuple(k for k in cadence if k != avoid[-2])
    approach = [k for k in cadence if k != notes[-1] and abs(notes[-1] - k) <= 4]
    notes.extend((rng.choice(approach or cadence), tonic))
    beats = [rhythm[i % 4] for i in range(count)]
    beats[-2:] = (1, 2)
    title = "限键即兴 · " + "".join(map(str, allowed)) if allowed else "即兴小品"
    return Score(title, tuple(notes), tuple(beats), TEMPO[style], style, True, allowed)


def variation(previous, rng, *, keep_start):
    if not previous.original:
        raise ValueError("请先创作一段原创旋律。")
    n = len(previous.keys)
    motif = previous.keys[: min(4, n - 2)] if keep_start else ()
    updated = compose(rng, n, previous.style, motif, avoid=previous.keys, allowed=previous.allowed)
    return replace(updated, beats=previous.beats[: len(motif)] + updated.beats[len(motif) :])
