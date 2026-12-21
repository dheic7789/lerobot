"""Deterministic dry-run. Every acknowledged drop changes the simulated board exactly once."""

from dataclasses import dataclass
from time import monotonic

from ..robot import Cancelled, check_cancel
from .model import Board, Plan, Transfer
from .music import Score

GRIP_PHASES = ("靠近", "下降", "合拢", "提起", "移送", "放下", "松开", "返回")
FAULTS = {"normal": "正常", "grip": "模拟夹空", "uncertain": "首音不确定", "drop": "放置未确认"}


@dataclass(frozen=True)
class Tick:
    board: Board
    index: int
    action: Transfer | Score
    phase: str
    duration: float
    note_index: int = -1

    @property
    def key(self):
        return self.action.keys[self.note_index] if self.note_index >= 0 else None


@dataclass(frozen=True)
class Result:
    status: str
    board: Board
    keys: tuple[int, ...]
    reason: str
    completed: int
    uncertain_board: bool = False


def rehearse(plan: Plan, cancel, notify, *, fault="normal", realtime=False):
    """No hardware adapter is reachable through this API. No silent retry or fallthrough."""
    if plan.preview or fault not in FAULTS:
        raise ValueError("请重新生成可模拟的任务。")
    board = plan.start
    played = []
    completed = 0
    handling = False

    def result(status, reason):
        return Result(status, board, tuple(played), reason, completed, handling)

    def emit(tick, end=None):
        check_cancel(cancel)
        notify(tick)
        if realtime:
            cancel.wait(max(0, end - monotonic()) if end is not None else tick.duration)
        check_cancel(cancel)

    try:
        for index, action in enumerate(plan.steps, 1):
            check_cancel(cancel)
            if isinstance(action, Transfer):
                after = board.after(action)
                for phase in GRIP_PHASES:
                    if phase == "合拢":
                        handling = True
                    duration = 0.60 if phase in ("靠近", "移送", "返回") else 0.28
                    emit(Tick(board, index, action, phase, duration))
                    if phase == "合拢" and fault == "grip":
                        handling = False
                        return result("blocked", "模拟夹空，物品仍在原处。未继续后面的任务。")
                    if phase == "松开":
                        if fault == "drop":
                            return result("blocked", "放置结果不确定。请重置或重新核对桌面。")
                        board = after
                        handling = False
            else:
                # Deadlines prevent UI overhead from accumulating across a full song.
                deadline = monotonic()
                for i, (key, beats) in enumerate(zip(action.keys, action.beats, strict=True)):
                    check_cancel(cancel)
                    played.append(key)
                    duration = beats * 60 / action.bpm
                    deadline += duration
                    emit(Tick(board, index, action, "演奏", duration, i), deadline)
                    if fault == "uncertain":
                        return result("blocked", "首音反馈不确定，暂停演奏。已经放好的物品保持原位。")
            completed += 1
        return result("done", "模拟完成。")
    except Cancelled:
        return result(
            "stopped", "已中止模拟。" + ("物品状态待复核，请重置或重新核对桌面。" if handling else "")
        )
