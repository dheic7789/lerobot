"""Live symbolic view of a simulated tabletop and seven keys, independent of the serial path."""

import tkinter as tk
from time import monotonic

from ..arm_widgets import FONT, GREEN, INK, LINE, MUTED, WHITE
from .model import Transfer
from .rehearsal import GRIP_PHASES

PALETTE = {
    "红": ("#d54c44", "#a12b25", "#fa9c7b"),
    "蓝": ("#267acc", "#185089", "#7bc1ff"),
    "绿": ("#198c70", "#10614d", "#71d8ab"),
}
MINT = "#dff4ea"
BASE = "#ebf0f3"


class Stage(tk.Canvas):
    """Top-down schematic. Positions are not a workspace scale or a collision model."""

    def __init__(self, parent, board):
        super().__init__(parent, width=360, height=225, bg=WHITE, highlightthickness=0)
        self.board = board
        self.score = self.tick = self.timer = None
        self.start_time = 0
        self.bind("<Configure>", lambda _event: self.paint())
        self.bind("<Destroy>", lambda _event: self.cancel_timer())

    def cancel_timer(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None

    def show(self, board, score=None, tick=None):
        self.cancel_timer()
        self.board, self.score, self.tick = board, score, tick
        self.start_time = monotonic()
        self.paint()

    def _animate(self):
        self.timer = None
        self.paint()

    def _shape(self, x, y, r, piece):
        accent, shadow, shine = PALETTE[piece.color]
        self.create_oval(x - r, y + r * 0.38, x + r, y + r * 1.2, fill="#c2d0d3", outline="")
        if piece.shape == "球":
            self.create_oval(x - r, y - r, x + r, y + r, fill=shadow, outline="")
            self.create_oval(x - r, y - r, x + 0.92 * r, y + 0.76 * r, fill=accent, outline="")
            self.create_oval(x - 0.62 * r, y - 0.63 * r, x - 0.1 * r, y - 0.22 * r, fill=shine, outline="")
        else:
            self.create_rectangle(x - r, y - 0.7 * r, x + r, y + r, fill=shadow, outline="")
            self.create_rectangle(x - r, y - r, x + r, y + 0.63 * r, fill=accent, outline="")
            self.create_line(x - r * 0.72, y - r * 0.81, x + r * 0.66, y - r * 0.81, fill=shine, width=2)

    def _text(self, x, y, value, *, color=INK, size=10, bold=False, anchor="center"):
        self.create_text(
            x, y, text=value, anchor=anchor, fill=color, font=(FONT, size, "bold" if bold else "normal")
        )

    def paint(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 100 or h < 100:
            return
        tick, board = self.tick, self.board
        small = w < 500 or h < 340
        size = 9 if small else 10
        r = max(9, min(26, w * 0.042, h * 0.063))
        top = h * 0.55
        self.create_rectangle(0, 0, w, top, fill="#f3f7f8", outline="")
        pos = {i: (w * (0.31 + 0.19 * (i - 1)), top * 0.49) for i in (1, 2, 3)}
        bins = {"左": (w * 0.11, top * 0.49), "右": (w * 0.89, top * 0.49)}
        on_move = tick is not None and isinstance(tick.action, Transfer)
        if on_move:
            action, phase = tick.action, tick.phase
            src = pos[action.slot]
            dst = bins[action.bin]
            self.create_line(
                *src,
                src[0],
                top * 0.13,
                dst[0],
                top * 0.13,
                *dst,
                fill="#7cbab0",
                width=2,
                dash=(4, 3),
                arrow="last",
            )
        for name, items in (("左", board.left), ("右", board.right)):
            x, y = bins[name]
            chosen = on_move and action.bin == name
            self.create_rectangle(
                x - 0.082 * w,
                y - 0.25 * top,
                x + 0.082 * w,
                y + 0.25 * top,
                fill=MINT if chosen else "#dfebee",
                outline=GREEN if chosen else "#b8cbcf",
                width=2,
            )
            self.create_line(
                x - w * 0.08, y - 0.23 * top, x + w * 0.08, y - 0.23 * top, fill=WHITE, width=2
            )
            self._text(
                x,
                top * 0.86,
                f"{name}盒 · {len(items)}",
                color=GREEN if chosen else MUTED,
                size=size,
                bold=chosen,
            )
            for j, p in enumerate(items):
                self._shape(x + (j - (len(items) - 1) / 2) * r * 1.1, y, r * 0.54, p)
        for i, piece in enumerate(board.pads, 1):
            x, y = pos[i]
            chosen = on_move and action.slot == i and tick.phase != "返回"
            self.create_oval(
                x - r * 1.62,
                y - r * 1.62,
                x + r * 1.62,
                y + r * 1.62,
                fill=WHITE,
                outline=GREEN if chosen else "#ccd9df",
                width=2,
            )
            self._text(
                x,
                top * 0.86,
                f"{i}  {piece.label if piece else '空'}",
                size=size,
                color=INK if piece else MUTED,
                bold=chosen,
            )
            if piece and not (chosen and phase in ("提起", "移送", "放下", "松开")):
                self._shape(x, y, r, piece)
        if on_move:
            fraction = min(1.0, (monotonic() - self.start_time) / tick.duration)
            smooth = fraction * fraction * (3 - 2 * fraction)
            origin = (w * 0.50, top * 0.12)
            points = (origin, src, src, src, src, dst, dst, dst, origin)
            j = GRIP_PHASES.index(phase)
            a, b = points[j], points[j + 1]
            x, y = (a[k] + (b[k] - a[k]) * smooth for k in (0, 1))
            if phase == "移送":
                y -= top * 0.35 * 4 * smooth * (1 - smooth)
            if phase in ("提起", "移送", "放下", "松开"):
                self._shape(x, y, r, action.piece)
            gap = r * (1.08 if phase in ("合拢", "提起", "移送", "放下") else 1.45)
            if phase == "合拢":
                gap = r * (1.45 - 0.37 * smooth)
            if phase == "松开":
                gap = r * (1.08 + 0.37 * smooth)
            for direction in (-1, 1):
                edge = x + gap * direction
                self.create_line(
                    x,
                    y - r * 1.27,
                    edge,
                    y - r * 1.27,
                    edge,
                    y + r * 0.40,
                    edge - direction * r * 0.14,
                    y + r * 0.40,
                    fill=INK,
                    width=4,
                    joinstyle="round",
                )
            if fraction < 1 and self.timer is None:
                self.timer = self.after(24, self._animate)
        self._piano(w, h, top, small)

    def _piano(self, w, h, top, small):
        tick = self.tick
        active = tick.key if tick else None
        # Briefly release the white key even when the next note has the same pitch.
        lit = active
        if active:
            remaining = tick.duration * 0.82 - (monotonic() - self.start_time)
            if remaining <= 0:
                lit = None
            elif self.timer is None:
                self.timer = self.after(max(1, round(remaining * 1000)), self._animate)
        left, right = w * 0.05, w * 0.95
        y1, y2 = top + h * 0.12, h * 0.97
        if self.score:
            position = tick.note_index if active else -1
            n = len(self.score.keys)
            count = min(n, 14 if w < 520 else 21)
            start = max(0, position) // count * count
            end = min(start + count, n)
            for i in range(start, end):
                x = left + (i - start + 0.5) * (right - left) / count
                if i == position:
                    self.create_oval(
                        x - 11, top + h * 0.06 - 11, x + 11, top + h * 0.06 + 11, fill=GREEN, outline=""
                    )
                self._text(
                    x,
                    top + h * 0.06,
                    str(self.score.keys[i]),
                    color=WHITE if i == position else INK,
                    bold=True,
                    size=9 if small else 11,
                )
        else:
            self._text(w / 2, top + h * 0.06, "七键钢琴  ·  等待乐谱", size=9, color=MUTED)
        u = (right - left) / 7
        for i in range(7):
            x = left + u * i
            pressed = i + 1 == lit
            self.create_rectangle(
                x + 1, y1, x + u - 1, y2, fill=GREEN if pressed else "#fbfcfd", outline="#bdcdd4", width=1
            )
            self.create_line(x + 2, y2 - 2, x + u - 2, y2 - 2, fill="#064941" if pressed else LINE, width=3)
            self._text(
                x + u / 2,
                y2 - (y2 - y1) * 0.22,
                str(i + 1),
                size=10 if small else 12,
                color=WHITE if pressed else INK,
                bold=True,
            )
        for i in (1, 2, 4, 5, 6):
            x = left + i * u
            self.create_rectangle(
                x - u * 0.23, y1, x + u * 0.23, y1 + (y2 - y1) * 0.54, fill=INK, outline=""
            )
