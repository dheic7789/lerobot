# -*- coding: utf-8 -*-
"""井字棋规则和 Minimax 决策。棋盘格编号 1~9，与打印纸一致。"""

from __future__ import annotations

from functools import lru_cache

LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


def winner(board: tuple[str, ...] | list[str]) -> str | None:
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return None


def available(board) -> list[int]:
    return [index for index, value in enumerate(board) if not value]


def best_move(board, ai_mark: str, human_mark: str) -> int:
    state = tuple(board)

    @lru_cache(maxsize=None)
    def minimax(position: tuple[str, ...], turn: str) -> tuple[int, int]:
        won = winner(position)
        if won == ai_mark:
            return 1, -1
        if won == human_mark:
            return -1, -1
        empty = available(position)
        if not empty:
            return 0, -1
        options = []
        for move in empty:
            next_position = list(position)
            next_position[move] = turn
            score, _ = minimax(tuple(next_position), human_mark if turn == ai_mark else ai_mark)
            options.append((score, move))
        if turn == ai_mark:
            return max(options, key=lambda item: (item[0], -item[1]))
        return min(options, key=lambda item: (item[0], item[1]))

    return minimax(state, ai_mark)[1]
