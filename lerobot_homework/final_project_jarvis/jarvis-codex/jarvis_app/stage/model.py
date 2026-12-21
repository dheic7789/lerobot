"""Typed tabletop state. A pad is a symbolic ID, never a pixel or motor coordinate."""

from dataclasses import dataclass, replace
from typing import Literal

from .music import Score

COLORS = ("红", "绿", "蓝")
SHAPES = ("球", "方块")
BINS = ("左", "右")


@dataclass(frozen=True)
class Piece:
    color: str
    shape: str

    def __post_init__(self):
        if self.color not in COLORS or self.shape not in SHAPES:
            raise ValueError("目前支持红、绿、蓝三色的球和方块。")

    @property
    def label(self):
        return self.color + self.shape


@dataclass(frozen=True)
class Board:
    pads: tuple[Piece | None, ...]
    left: tuple[Piece, ...] = ()
    right: tuple[Piece, ...] = ()

    def __post_init__(self):
        if (
            not all(isinstance(v, tuple) for v in (self.pads, self.left, self.right))
            or len(self.pads) != 3
            or len(self.items) + len(self.left) + len(self.right) > 3
            or any(p is not None and not isinstance(p, Piece) for p in self.pads)
            or any(not isinstance(p, Piece) for p in self.left + self.right)
        ):
            raise ValueError("请核对三个取物位，每个位置只放一件。")

    @classmethod
    def from_labels(cls, *labels):
        if len(labels) > 3:
            raise ValueError("三个位置最多放三件。")
        pads = tuple(None if label in (None, "空", "") else Piece(label[0], label[1:]) for label in labels)
        return cls(pads + (None,) * (3 - len(labels)))

    @property
    def items(self):
        return tuple((i, p) for i, p in enumerate(self.pads, 1) if p is not None)

    def describe(self):
        row = "，".join(f"{i} 号位{p.label if p else '空'}" for i, p in enumerate(self.pads, 1))
        bins = [
            f"{where}盒里有" + "、".join(p.label for p in pieces)
            for where, pieces in zip(BINS, (self.left, self.right), strict=True)
            if pieces
        ]
        return "，".join([row] + bins) + "。"

    def after(self, transfer):
        if self.pads[transfer.slot - 1] != transfer.piece:
            raise ValueError("桌面已经变化，请重新确认目标。")
        pads = list(self.pads)
        pads[transfer.slot - 1] = None
        box = "left" if transfer.bin == "左" else "right"
        return replace(self, pads=tuple(pads), **{box: getattr(self, box) + (transfer.piece,)})


@dataclass(frozen=True)
class Transfer:
    slot: int
    piece: Piece
    bin: str

    def __post_init__(self):
        if (
            type(self.slot) is not int
            or not 1 <= self.slot <= 3
            or not isinstance(self.piece, Piece)
            or self.bin not in BINS
        ):
            raise ValueError("只允许从 1–3 号位置移入左右盒。")

    def describe(self):
        return f"把 {self.slot} 号位的{self.piece.label}放进{self.bin}盒"


@dataclass(frozen=True)
class Plan:
    start: Board
    steps: tuple[Transfer | Score, ...]
    reason: str
    source: str = "本地"
    preview: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.start, Board)
            or not isinstance(self.steps, tuple)
            or not 1 <= len(self.steps) <= 4
        ):
            raise ValueError("一次任务最多移动三件物品并演奏一次。")
        board = self.start
        for i, step in enumerate(self.steps):
            if isinstance(step, Transfer):
                board = board.after(step)
            elif not isinstance(step, Score) or i != len(self.steps) - 1:
                raise ValueError("演奏仅可作为最后一步。")

    @property
    def score(self):
        return self.steps[-1] if isinstance(self.steps[-1], Score) else None

    def describe(self):
        lines = [self.reason] + [f"{i}. {step.describe()}" for i, step in enumerate(self.steps, 1)]
        if self.score:
            lines.append("简谱  " + " ".join(map(str, self.score.keys)))
        return "\n".join(lines)


@dataclass(frozen=True)
class Answer:
    message: str
    plan: Plan | None = None
    suggestion: str = ""


@dataclass(frozen=True)
class Target:
    color: str = ""
    shape: str = ""
    which: Literal["", "left", "right", "all", "easy", "1", "2", "3"] = ""
    candidates: tuple[int, ...] = ()

    def matches(self, board):
        hits = tuple(
            (i, p)
            for i, p in board.items
            if (not self.color or p.color == self.color)
            and (not self.shape or p.shape == self.shape)
            and (not self.candidates or i in self.candidates)
        )
        if self.which in ("1", "2", "3"):
            return tuple((i, p) for i, p in hits if str(i) == self.which)
        if self.which == "easy":
            # Prefer a flat-sided object at a taught pad. Do not guess if tied.
            return tuple(item for item in hits if item[1].shape == "方块") or hits
        if self.which in ("left", "right"):
            return hits[:1] if self.which == "left" else hits[-1:]
        return hits

    @property
    def label(self):
        return self.color + (self.shape or "物品")


@dataclass(frozen=True)
class Move:
    target: Target
    bin: str = ""


@dataclass(frozen=True)
class Play:
    kind: str
    style: str = "明朗"
    notes: tuple[int, ...] = ()
    count: int = 12
    subject: Target | None = None
    allowed: tuple[int, ...] = ()


@dataclass(frozen=True)
class Test:
    target: Target
    op: str
    other: Target | int | None = None

    def evaluate(self, board):
        n = len(self.target.matches(board))
        info = f"取物位上有 {n} 个{self.target.label}"
        if self.op in ("多", "少", "一样多"):
            m = len(self.other.matches(board))
            info += f"，{m} 个{self.other.label}"
            ok = {"多": n > m, "少": n < m, "一样多": n == m}[self.op]
        elif self.op in ("至少", "正好", "超过", "少于"):
            m = self.other
            ok = {"至少": n >= m, "正好": n == m, "超过": n > m, "少于": n < m}[self.op]
        else:
            ok = (n > 0) if self.op == "有" else (n == 0)
        return ok, info + "，条件" + ("成立。" if ok else "不成立。")


@dataclass(frozen=True)
class Task:
    actions: tuple[Move | Play, ...]
    condition: Test | None = None
    otherwise: tuple[Move | Play, ...] = ()
    preview: bool = False
