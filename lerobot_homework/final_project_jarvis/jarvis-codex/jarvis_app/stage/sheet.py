"""Portable, non-authorizing task sheet. No coordinates, drivers, model calls or file references."""

import json
from hashlib import sha256

from ..preflight import save_report
from ..strict_json import read_config
from .model import Board, Plan, Transfer
from .music import Score


def fingerprint(data):
    return sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def document(plan):
    if not isinstance(plan, Plan) or plan.preview:
        raise ValueError("仅可导出已生成的任务方案，不能导出只读预览。")
    if plan.start.left or plan.start.right:
        raise ValueError("导出任务单前，请重置桌面并明确三个起始位置，左右盒应为空。")
    result = {
        "kind": "jarvis_stage_task",
        "version": 1,
        "pads": [p.label if p else "空" for p in plan.start.pads],
        "transfers": [
            {"slot": step.slot, "box": step.bin} for step in plan.steps if isinstance(step, Transfer)
        ],
        "music": None,
    }
    if plan.score:
        score = plan.score
        result["music"] = {"keys": list(score.keys), "beats": list(score.beats), "bpm": score.bpm}
    return result


def parse(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"kind", "version", "pads", "transfers", "music"}
        or data["kind"] != "jarvis_stage_task"
        or type(data["version"]) is not int
        or data["version"] != 1
    ):
        raise ValueError("任务单格式或版本无效。")
    labels = data["pads"]
    if (
        not isinstance(labels, list)
        or len(labels) != 3
        or not all(type(label) is str and label for label in labels)
    ):
        raise ValueError("任务单需要三个明确的起始位置。")
    board = Board.from_labels(*labels)
    moves = data["transfers"]
    if not isinstance(moves, list) or len(moves) > 3:
        raise ValueError("取放次数无效。")
    steps = []
    for item in moves:
        if (
            not isinstance(item, dict)
            or set(item) != {"slot", "box"}
            or type(item["slot"]) is not int
            or not 1 <= item["slot"] <= 3
        ):
            raise ValueError("取物目标无效。")
        slot = item["slot"]
        steps.append(Transfer(slot, board.pads[slot - 1], item["box"]))
    score = data["music"]
    if score is not None:
        if (
            not isinstance(score, dict)
            or set(score) != {"keys", "beats", "bpm"}
            or not isinstance(score["keys"], list)
            or not isinstance(score["beats"], list)
        ):
            raise ValueError("乐谱格式不正确。")
        steps.append(Score("任务单乐谱", tuple(score["keys"]), tuple(score["beats"]), score["bpm"]))
    return Plan(board, tuple(steps), "请核对物品、空盒和曲谱。", source="任务单")


def save(path, plan):
    data = document(plan)
    parse(data)
    save_report(path, data)


def load(path):
    return parse(read_config(path)[0])
