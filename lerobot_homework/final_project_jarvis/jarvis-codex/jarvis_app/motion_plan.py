"""Joint-space recipe previews. All execution in this module is in memory."""

from dataclasses import dataclass
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from .preflight import JOINT_IDS, valid_bounds
from .robot import check_cancel
from .strict_json import read_config


POSE_LABELS = {"home": "原位", "left": "左侧", "right": "右侧", "ready": "准备位"}
POSE_NAMES = {
    "原位": "home", "左": "left", "左侧": "left", "左边": "left", "右": "right",
    "右侧": "right", "右边": "right", "准备位": "ready", **{name: name for name in POSE_LABELS},
}
STEP_SEPARATOR = re.compile(r"然后|接着|随后|最后|再|[，,。；;、！？?!]|\bthen\b", re.IGNORECASE)
POSE_COMMAND = re.compile(
    r"(?:请)?(?:先)?(?:移动到|移到|前往|回到|去|到|回|向|往)?"
    r"(原位|左侧|左边|左|右侧|右边|右|准备位|home|left|right|ready)(?:动|停住)?",
    re.IGNORECASE,
)
MAX_WAYPOINTS = 12
MAX_FRAMES = 1000


@dataclass(frozen=True)
class Profile:
    synthetic: bool
    origin: str
    max_step: int
    limits: tuple[tuple[int, int], ...]
    poses: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class MotionPlan:
    synthetic: bool
    start: tuple[int, ...]
    waypoints: tuple[tuple[str, tuple[int, ...]], ...]
    frames: tuple[tuple[int, ...], ...]

    def describe(self):
        source = "合成工位" if self.synthetic else "导入工位"
        rows = [f"关节预演 · {source} · 仅模拟", f"起点 J1–J6（步） {list(self.start)}"]
        rows.extend(f"{index}. {POSE_LABELS.get(name, '点动')} {list(target)}"
                    for index, (name, target) in enumerate(self.waypoints, start=1))
        moved = [
            f"J{index + 1}" for index, start in enumerate(self.start)
            if any(target[index] != start for _, target in self.waypoints)
        ]
        axes = "、".join(moved) or "无"
        rows.append(f"涉及关节 {axes}，共 {len(self.frames)} 个模拟增量。")
        return "\n".join(rows)


def _steps(values, limits, label):
    if not isinstance(values, (list, tuple)) or len(values) != len(JOINT_IDS):
        raise ValueError(f"{label}需要六个关节步数。")
    for joint, value, (lower, upper) in zip(JOINT_IDS, values, limits, strict=True):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{label}的 J{joint} 关节步数超出配置范围或不是整数。")
    return tuple(values)


def parse_profile(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("工位配置需要 version=1。")
    source = data.get("source")
    if source not in ("synthetic", "recorded"):
        raise ValueError("工位配置 source 须为 synthetic 或 recorded。")
    raw_limits = data.get("joint_limits")
    if not isinstance(raw_limits, dict) or set(raw_limits) != {str(joint) for joint in JOINT_IDS}:
        raise ValueError("工位配置需要 J1–J6 的关节范围。")
    limits = []
    for joint in JOINT_IDS:
        item = raw_limits[str(joint)]
        if not isinstance(item, dict):
            raise ValueError(f"J{joint} 范围格式无效。")
        bounds = item.get("min_step"), item.get("max_step")
        if not valid_bounds(bounds):
            raise ValueError(f"J{joint} 范围端点无效。")
        limits.append(bounds)

    max_step = data.get("max_step")
    if type(max_step) is not int or not 1 <= max_step <= 10:
        raise ValueError("工位预演的 max_step 须为 1–10 的整数。")
    raw_poses = data.get("poses")
    origin = data.get("origin")
    if (not isinstance(raw_poses, dict) or not isinstance(origin, str) or origin not in raw_poses
            or not set(raw_poses).issubset(POSE_LABELS)):
        raise ValueError("工位名称须为 home、left、right、ready，且 origin 必须存在。")
    poses = {name: _steps(position, limits, POSE_LABELS[name]) for name, position in raw_poses.items()}
    return Profile(source == "synthetic", origin, max_step, tuple(limits), MappingProxyType(poses))


def load_profile(path: Path):
    try:
        data, _ = read_config(path)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError("无法读取工位配置 JSON。") from error
    return parse_profile(data)


def sample_profile():
    return parse_profile({
        "version": 1, "source": "synthetic", "origin": "home", "max_step": 5,
        "joint_limits": {str(j): {"min_step": 400, "max_step": 600} for j in JOINT_IDS},
        "poses": {
            "home": [500, 500, 500, 500, 500, 500],
            "left": [520, 493, 505, 500, 500, 500],
            "right": [480, 507, 495, 500, 500, 500],
            "ready": [500, 490, 510, 500, 500, 500],
        },
    })


def parse_route(text):
    normalized = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
    parts = [part.strip() for part in STEP_SEPARATOR.split(normalized) if part.strip()]
    if not 1 <= len(parts) <= MAX_WAYPOINTS:
        raise ValueError(f"工位路线需要 1–{MAX_WAYPOINTS} 步。")
    route = []
    for part in parts:
        match = POSE_COMMAND.fullmatch(part)
        if match is None:
            raise ValueError("工位路线不明确。可以说「先去左边，然后去右边，最后回原位」。")
        route.append(POSE_NAMES[match[1].lower()])
    return route


def plan_route(profile, start, route):
    position = _steps(start, profile.limits, "预演起点")
    start = position
    if not 1 <= len(route) <= MAX_WAYPOINTS:
        raise ValueError(f"工位路线需要 1–{MAX_WAYPOINTS} 步。")
    frames, waypoints = [], []
    for name in route:
        if name not in profile.poses:
            raise ValueError(f"配置没有「{POSE_LABELS.get(name, name)}」工位。")
        target = profile.poses[name]
        waypoints.append((name, target))
        deltas = tuple(end - begin for begin, end in zip(position, target, strict=True))
        distance = max(map(abs, deltas))
        count = (distance + profile.max_step - 1) // profile.max_step
        if len(frames) + count > MAX_FRAMES:
            raise ValueError("插值步数超限，请把路线拆成几段预演。")
        frames.extend(tuple(begin + delta * index // count
                            for begin, delta in zip(position, deltas, strict=True))
                      for index in range(1, count + 1))
        position = target
    return MotionPlan(profile.synthetic, start, tuple(waypoints), tuple(frames))


def simulate(plan, cancel, on_frame):
    for frame in plan.frames:
        cancel.wait(0.025)
        check_cancel(cancel)
        on_frame(frame)
    check_cancel(cancel)
