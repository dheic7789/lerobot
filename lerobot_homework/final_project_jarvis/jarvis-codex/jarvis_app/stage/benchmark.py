"""Exhaust the 7^3 pad layouts with independent expected outcomes, without models or devices."""

import json
from collections import Counter
from itertools import product
from threading import Event

from .director import Director
from .model import Board
from .music import STAR

LABELS = ("空", "红球", "蓝球", "绿球", "红方块", "蓝方块", "绿方块")
NOTES = {"红": 1, "绿": 3, "蓝": 5}


def _layout_cases(scene):
    labels = tuple(v for v in scene if v != "空")
    reds = [i for i, v in enumerate(scene, 1) if v == "红球"]
    blues = [i for i, v in enumerate(scene, 1) if v == "蓝球"]
    blocks = [i for i, v in enumerate(scene, 1) if v.endswith("方块")]
    available = [i for i, v in enumerate(scene, 1) if v != "空"]
    easy = blocks or available

    yield "存在判断", "如果看到红色的小球就弹小星星，否则弹321", (), STAR if reds else (3, 2, 1)
    yield "数量比较", "如果红球比蓝球多就弹135，否则不动", (), (1, 3, 5) if len(reds) > len(blues) else ()
    yield "颜色正序", "按颜色从左到右弹", (), tuple(NOTES[v[0]] for v in labels)
    yield (
        "颜色反序",
        "按球色从右到左弹",
        (),
        tuple(NOTES[v[0]] for v in reversed(labels) if v.endswith("球")),
    )
    yield (
        "数量阈值",
        "如果红球至少两个就把所有红球放进左盒，再弹小星星",
        (tuple((i, "左") for i in reds) if len(reds) >= 2 else ()),
        STAR if len(reds) >= 2 else (),
    )
    if len(reds) > 1:
        yield "同色澄清", "先把红球夹到右边的盒子里，然后弹小星星", "clarify", ()
    else:
        yield (
            "唯一目标",
            "先把红球夹到右边的盒子里，然后弹小星星",
            tuple((i, "右") for i in reds),
            STAR if reds else (),
        )
    if len(easy) > 1:
        yield "易夹取并列", "把最容易夹的物品放进右盒", "clarify", ()
    else:
        yield "优先方块", "把最容易夹的物品放进右盒", tuple((i, "右") for i in easy), ()
    if len(available) > 1:
        yield (
            "放好后再选音",
            "把最左边的物品放进左盒，然后按剩下的颜色从左到右弹",
            ((available[0], "左"),),
            tuple(NOTES[v[0]] for v in labels[1:]),
        )
    else:
        yield "禁止只做前半段", "把最左边的物品放进左盒，然后按剩下的颜色从左到右弹", (), ()
    yield "末尾否定", "把红球放进左边的盒子再弹小星星，但不要现在执行", (), ()
    yield "保持不动", "如果没有红球就保持不动，否则弹135", (), (1, 3, 5) if reds else ()


def evaluate():
    groups = Counter()
    errors = []
    failed = 0
    learned = Director(seed=22)
    learned.ask("记住节目星光，如果有红球就把它放进左盒再弹小星星，否则弹135")
    if "星光" not in learned.programs or learned.pending is not None:
        raise AssertionError("未能只记录规则")
    for scene in product(LABELS, repeat=3):
        red = tuple((i, "左") for i, p in enumerate(scene, 1) if p == "红球")
        repeat = (
            "节目重新判断",
            "表演星光",
            "clarify" if len(red) > 1 else red,
            () if len(red) > 1 else STAR if red else (1, 3, 5),
        )
        for name, text, expected, keys in (*_layout_cases(scene), repeat):
            if name == repeat[0]:
                director = learned
                director.observe(Board.from_labels(*scene))
            else:
                director = Director(seed=22, board=Board.from_labels(*scene))
            groups[name] += 1
            response = director.ask(text)
            plan = director.pending
            if plan:
                moves = tuple((m.slot, m.bin) for m in plan.steps if hasattr(m, "slot"))
                outcome = director.run(plan, Event(), lambda _: None)
                actual = outcome.keys
                pads = list(scene)
                boxes = {"左": [], "右": []}
                for i, where in moves:
                    boxes[where].append(pads[i - 1])
                    pads[i - 1] = "空"
                final = tuple(p.label if p else "空" for p in outcome.board.pads)
                committed = (
                    outcome.status == "done"
                    and tuple(pads) == final
                    and boxes["左"] == [p.label for p in outcome.board.left]
                    and boxes["右"] == [p.label for p in outcome.board.right]
                )
            else:
                moves = "clarify" if director.question else ()
                actual = ()
                committed = director.board == Board.from_labels(*scene)
            if (moves, actual) != (expected, keys) or not committed:
                failed += 1
                if len(errors) < 5:
                    errors.append([name, scene, response.message])
    total = sum(groups.values())
    return {
        "layouts": len(LABELS) ** 3,
        "total": total,
        "passed": total - failed,
        "groups": dict(groups),
        "errors": errors,
    }


def main():
    stats = evaluate()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return int(bool(stats["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
