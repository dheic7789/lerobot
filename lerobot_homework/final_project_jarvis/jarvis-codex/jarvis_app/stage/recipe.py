"""Compile the entire score and transfer list before any operator can approve a segment."""

import re
from dataclasses import dataclass

from ..commission import DURATION_MS
from .model import Transfer
from .sheet import fingerprint
from .teaching import BOXES, GRIP_DRIFT, KINDS

# Conservative development limits, not measurements of the installed mechanism.
MAX_LEG = 60
MAX_JAW = 35
SETTLE = 2
UNIT_NAME = re.compile(r"key[1-7]|pad[1-3]_(?:block|ball)_(?:left|right)")


def beat_seconds(bpm):
    """One beat cannot ask the driver to chase the synthetic audio."""
    return max(60 / bpm, 4 * (DURATION_MS / 1000 + 0.12)) if bpm else 0


def lower_bound(plan):
    """Software wait times only. No I/O, operator review or retries are assumed."""
    seconds = 0
    for step in plan.steps:
        if isinstance(step, Transfer):
            seconds += 10 * DURATION_MS / 1000
        else:
            beat = beat_seconds(step.bpm)
            seconds += sum(max(4 * DURATION_MS / 1000, b * beat) for b in step.beats)
    return seconds


@dataclass(frozen=True)
class Point:
    name: str
    position: tuple[int, ...]


@dataclass(frozen=True)
class Unit:
    name: str
    park: tuple[int, ...]
    points: tuple[Point, ...]
    beats: float = 1

    @property
    def piano(self):
        return self.name.startswith("key")

    @property
    def identity(self):
        return fingerprint([self.name, self.park, [(p.name, p.position) for p in self.points]])

    @property
    def joints(self):
        return frozenset(
            i
            for point in self.points
            for i, (a, b) in enumerate(zip(self.park, point.position, strict=True), 1)
            if a != b
        )


@dataclass(frozen=True)
class Segment:
    label: str
    units: tuple[Unit, ...]
    bpm: int = 0

    @property
    def identity(self):
        return fingerprint([(u.identity, u.beats, self.bpm) for u in self.units])


def unit(book, name, beats=1):
    """Construct a reversible taught cycle. No interpolation between keyboard keys."""
    if not isinstance(name, str) or not UNIT_NAME.fullmatch(name):
        raise ValueError("请指定示教过的单键或取放任务。")
    park = book.at("park")
    opened = park[5]
    frames = []

    def add(label, grip=opened):
        position = book.at(label)[:5] + (grip,)
        before = frames[-1].position if frames else park
        deltas = tuple(abs(a - b) for a, b in zip(position, before, strict=True))
        if max(deltas) <= 2 * SETTLE:
            raise ValueError(f"{label} 与前一位置过近，无法区分到位。")
        if max(deltas[:5]) > MAX_LEG or deltas[5] > MAX_JAW:
            raise ValueError(f"{label} 与上一示教点间距过大。请核对工位，不能自动拆分。")
        if deltas[5] and max(deltas[:5]) != 0:
            raise ValueError("不能在改变夹爪开度的同时移动其他轴。")
        frames.append(Point(label, position))

    if name.startswith("key"):
        up = name + "_up"
        down = name + "_down"
        add(up)
        add(down)
        add(up)
        add("park")
    else:
        origin, box = name.rsplit("_", 1)
        above, touch, hold = (origin + "_" + suffix for suffix in ("up", "open", "hold"))
        closed = book.at(hold)[5]
        # Never take the first five coordinates from a closing pose. Any
        # significant shift means that the hold was not taught at this site.
        if any(abs(a - b) > GRIP_DRIFT for a, b in zip(book.at(hold)[:5], book.at(touch)[:5], strict=True)):
            raise ValueError("记录夹持开度时臂体位置发生变化，请重新示教。")
        add(above)
        add(touch)
        add(touch, closed)
        add(above, closed)
        add("park", closed)
        add(box + "_up", closed)
        add(box + "_open", closed)
        add(box + "_open")
        add(box + "_up")
        add("park")
    return Unit(name, park, tuple(frames), beats)


def requirements(plan):
    """Find the minimal set of independent readings and one-cycle tests for this sheet."""
    labels = ["park"]
    units = []
    for step in plan.steps:
        if isinstance(step, Transfer):
            source = f"pad{step.slot}_{KINDS[step.piece.shape]}"
            dest = BOXES[step.bin]
            labels.extend(
                (source + "_up", source + "_open", source + "_hold", dest + "_up", dest + "_open")
            )
            units.append(source + "_" + dest)
        else:
            for key in sorted(set(step.keys)):
                labels.extend((f"key{key}_up", f"key{key}_down"))
                units.append(f"key{key}")
    return tuple(dict.fromkeys(labels)), tuple(dict.fromkeys(units))


def checklist(plan, book=None):
    labels, units = requirements(plan)
    missing = [name for name in labels if not book or name not in book.poses]
    text = f"这份任务单需要 {len(labels)} 个位置、{len(units)} 项单独验收。"
    text += f"\n按当前程序，动作等待时间合计至少约 {lower_bound(plan):.1f} 秒，未计通信和人工确认。"
    if missing:
        text += f"\n待记录 {len(missing)} 个位置  " + "、".join(missing)
    if len({s.bin for s in plan.steps if isinstance(s, Transfer)}) != sum(
        isinstance(s, Transfer) for s in plan.steps
    ):
        text += "\n同一盒子多次接收物品，当前只可模拟。现场每盒限一件。"
    return text + "\n需验收的动作  " + "、".join(units)


def compile_plan(book, plan):
    if plan.preview or plan.start.left or plan.start.right:
        raise ValueError("现场任务单必须从两个空盒开始，不能使用仅预览的方案。")
    segments = []
    filled = set()
    for step in plan.steps:
        if isinstance(step, Transfer):
            dest = BOXES[step.bin]
            if dest in filled:
                raise ValueError("同一盒子接收第二件物品需要另行核对堆叠空间。现场请每盒只放一件。")
            filled.add(dest)
            name = f"pad{step.slot}_{KINDS[step.piece.shape]}_{dest}"
            segments.append(Segment(step.describe(), (unit(book, name),)))
        else:
            keys = tuple(
                unit(book, f"key{k}", beats) for k, beats in zip(step.keys, step.beats, strict=True)
            )
            segments.append(Segment(step.describe(), keys, step.bpm))
    return tuple(segments)


def preview(segments):
    lines = []
    shown = set()
    for i, segment in enumerate(segments, 1):
        lines.append(f"{i}. {segment.label}  共 {sum(len(u.points) for u in segment.units)} 个目标")
        for cycle in segment.units:
            if cycle.name in shown:
                continue
            shown.add(cycle.name)
            lines.append(f"  {cycle.name} 从 {list(cycle.park)} 出发")
            for point in cycle.points:
                lines.append(f"    {point.name:<18} {list(point.position)}")
    return "\n".join(lines)
