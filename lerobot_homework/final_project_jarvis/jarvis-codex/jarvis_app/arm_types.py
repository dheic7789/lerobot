"""Data shared by local planning, language interpretation and verified history."""
from dataclasses import dataclass

from .commission import MAX_DELTA
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS, Profile

JOINT_LABELS = ("底座", "肩关节", "肘关节", "腕俯仰", "腕旋转")
COUNTS = str.maketrans("一二两三四五六", "1223456")
NUM = r"[一二两三四五六1-6]"


@dataclass(frozen=True)
class Routine:
    name: str
    start: str
    route: tuple[str, ...]


@dataclass(frozen=True)
class JogQuestion:
    joint: int
    sign: int | None
    count: int | None
    preview: bool = False


@dataclass(frozen=True)
class Jog:
    joint: int
    delta: int

    def __post_init__(self):
        if type(self.joint) is not int or not 1 <= self.joint <= len(JOINT_LABELS):
            raise ValueError("点动只支持 J1–J5，请核对关节。")
        if type(self.delta) is not int or not 1 <= abs(self.delta) <= MAX_DELTA:
            raise ValueError(f"点动需要明确的正向或负向 1–{MAX_DELTA} 步。")

    def describe(self):
        return f"J{self.joint} {JOINT_LABELS[self.joint-1]} {self.delta:+d} 步"


@dataclass(frozen=True)
class Intent:
    """Read-only by default. Only 'motion' may become an executable proposal."""
    kind: str
    reason: str
    route: tuple[str, ...] = ()
    jog: Jog | None = None
    source: str = "本地"
    question: JogQuestion | None = None
    routine: Routine | None = None

    def __post_init__(self):
        if self.kind in ("motion", "preview"):
            if bool(self.route) == (self.jog is not None):
                raise ValueError("每次只支持工位路线或单关节点动。")
            if len(self.route) > MAX_WAYPOINTS or any(name not in POSE_LABELS for name in self.route):
                raise ValueError("工位名称无效或路线太长。")
        elif self.route or self.jog is not None:
            raise ValueError("非运动回复不得携带目标。")

    def describe(self):
        return self.jog.describe() if self.jog else " → ".join(POSE_LABELS[p] for p in self.route)


@dataclass(frozen=True)
class Travel:
    """A completed, independently verified task, not the requested or planned route."""
    intent: Intent
    start: tuple[int, ...]
    end: tuple[int, ...]


@dataclass(frozen=True)
class Context:
    position: tuple[int, ...]
    profile: Profile | None = None
    last: Travel | None = None
    pending: Intent | None = None
    colors: tuple[str, ...] = ()
    question: JogQuestion | None = None
    routines: tuple[Routine, ...] = ()
    # None is simulation. An empty set means no actuator has passed its first trial.
    accepted: frozenset[int] | None = None

    def identify(self, position=None):
        if self.profile is None:
            return None
        value = self.position if position is None else position
        matches = [k for k,v in self.profile.poses.items() if value == v]
        return matches[0] if len(matches) == 1 else None

    def require_position(self, position=None):
        name = self.identify(position)
        if not name:
            raise ValueError("当前位置没有唯一匹配的工位，请核对六轴读数和工位表。")
        return name

    def previous(self):
        if self.last is None:
            raise ValueError("没有可引用的已完成动作。预览或中断的动作不算完成。")
        if self.last.end != self.position:
            raise ValueError("位置已经变化，不能沿用上次动作。请重新说明目标。")
        return self.last
