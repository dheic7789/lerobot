"""让棋功能：对局中玩家说"可不可以让我一步"，JARVIS 这一手放弃最佳封堵。

设计约束（与现有代码的边界）：
- 不修改 chess_music.decide_move / 期末项目/ttt_logic.py 等现有函数；
- 对外只提供 Mercy（每局一次的状态机）、is_mercy_request（关键词判定）、
  choose_with_mercy（在原 decide_move 基础上做"让一步"的次优选择）；
- 语音识别复用 piece_colors.local_hearing() 的本机 Vosk 模型，不新增依赖。
"""

from __future__ import annotations

import re

from .chess_music import DEFAULT, decide_move


# 玩家求饶的说法。Vosk 小模型的中文输出一般没有标点，这里按子串匹配。
MERCY_PATTERNS = (
    "让我一步", "让一步", "让我一下", "让着我", "让着我点", "放点水",
    "手下留情", "求饶", "饶了我", "让让我", "别堵我", "让我赢",
)


class Mercy:
    """每局最多一次；至少下满 2 手（O、X 各一）之后才允许触发。"""

    def __init__(self, min_moves: int = 2):
        self.min_moves = min_moves
        self.used = False
        self.armed = False   # 玩家已求饶，下一手 JARVIS 让棋

    @property
    def available(self):
        return not self.used

    def reset(self):
        self.used = False
        self.armed = False

    def request(self, moves_count: int) -> tuple[bool, str]:
        """玩家求饶。返回 (是否接受, 提示文本)。"""
        if self.used:
            return False, "这局已经让过一步了，好好下。"
        if moves_count < self.min_moves:
            return False, "还没下几手就想求饶？先下两步再说。"
        self.armed = True
        self.used = True
        return True, "好吧，这一手让你一步。"

    def consume(self) -> bool:
        """JARVIS 回合开始时调用一次：若已 armed 则消耗掉。"""
        if self.armed:
            self.armed = False
            return True
        return False


def is_mercy_request(text: str) -> bool:
    """识别玩家是否在求饶。"""
    if not text:
        return False
    spoken = re.sub(r"[\s，。,.！!、？?]", "", text)
    return any(p in spoken for p in MERCY_PATTERNS)


def choose_with_mercy(board, mercy: Mercy, config=DEFAULT):
    """JARVIS 的回合。未触发让棋时与 decide_move 完全一致。

    触发让棋时的策略：
    1. 自己能连三仍然照赢（不让玩家觉得机器人"演"得太假）；
    2. 否则刻意放弃封堵玩家的连线，改选一个"中心→角→边"的空格。
       由于原 decide_move 只往后看一步，玩家下一手就有机会连成三。
    """
    mercy_move = mercy.consume()
    best, why = decide_move(board, config)
    if not mercy_move or config != DEFAULT:
        return best, why
    free = [i for i, v in enumerate(board) if not v]
    win = [i for i in free if _wins(board, i, "X")]
    if win:
        return best, why
    fallback = [i for i in (4, 0, 8, 2, 6, 1, 3, 5, 7) if i in free]
    block = [i for i in free if _wins(board, i, "O")]
    candidates = [i for i in fallback if i not in block]
    if not candidates:
        return best, why
    return candidates[0], "让你一步"


def _wins(board, index, mark):
    b = list(board)
    b[index] = mark
    for a, c, d in ((0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)):
        if b[a] == b[c] == b[d] == mark:
            return True
    return False


def listen_mercy(cancel, hearing=None):
    """听一句话，判断是否在求饶。麦克风不可用时抛 ValueError。"""
    from .piece_colors import local_hearing
    from .robot import check_cancel
    from .hearing import AudioUnavailable
    try:
        raw = (hearing or local_hearing()).recognize(None, cancel)
    except (AudioUnavailable, OSError, ImportError):
        raise ValueError("本地语音不可用，请检查麦克风，或点按钮求饶") from None
    check_cancel(cancel)
    return raw
