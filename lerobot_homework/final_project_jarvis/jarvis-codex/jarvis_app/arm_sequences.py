"""A bounded grammar for named actions. Resolve future starts without moving anything."""
from dataclasses import replace
import re

from .arm_routines import recall
from .arm_types import COUNTS, NUM, Intent
from .conditional_motion import HOLD
from .motion_plan import MAX_WAYPOINTS, POSE_NAMES, POSE_LABELS


ORDER_WORDS = r"左手边|右手边|准备工位|初始位置|出发点|起点|原点|" + "|".join(
    sorted(POSE_NAMES, key=len, reverse=True)
)
SPLIT = re.compile(r"接下来|接着|然后|随后|之后|最后|收尾|再|[，,。;；、]+")
ITEM = re.compile(
    rf"(?:请|帮我|麻烦你|麻烦|让机械臂|机械臂)?(?:先)?"
    rf"(?:移动至|移动到|移至|移到|挪到|前往|去到|去|到|回到|回|返回|转到|往|向|走到|停在)?"
    rf"(?P<target>{ORDER_WORDS})(?:工位|的位置|位置)?(?:动|走一趟|走一遍|一趟|一下|停住|吧)?"
    )
ORIGIN = re.compile(rf"^(?:请)?从(?P<name>{ORDER_WORDS})出发,?")
REPEAT = re.compile(rf",?(?:整套做|整套重复|整条路线重复|整套动作做|重复)(?P<count>{NUM})(?:次|遍|轮)$")
INCOMPLETE = re.compile(r"(?:再|然后|接着|随后|最后|之后|接下来|收尾)$")
OPPOSITE = ("另一边","去另一边","换另一边","换到另一边","去对面","换边")


def pose(token, context):
    if token in ("起点", "出发点"):
        return context.require_position()
    if token in POSE_NAMES:
        return POSE_NAMES[token]
    return {"左手边":"left", "右手边":"right", "初始位置":"home", "原点":"home",
            "准备工位":"ready"}[token]


def _sweep(text, context):
    match = re.fullmatch(
        rf"(?:请|帮我|麻烦)?(?:先)?(?P<side>左右|右左|左边和右边|右边和左边)(?:两边|两侧)?"
        rf"(?:来回|交替|分别|各|都)(?:去|走|跑)?(?P<count>{NUM})(?:次|趟|轮|遍)"
        rf"(?:,?(?:最后|然后|再|收尾)?(?:回到|回|去|停在|到)(?P<tail>{ORDER_WORDS}))?", text)
    if not match:
        return None
    pair = ("left","right") if match["side"].startswith("左") else ("right","left")
    count = int(match["count"].translate(COUNTS))
    route = pair * count
    if match["tail"]:
        route += (pose(match["tail"], context),)
    return Intent("motion", f"每轮先去{POSE_LABELS[pair[0]]}再去{POSE_LABELS[pair[1]]}，共 {count} 轮。", route)


def _parts(text, context, *, active):
    parts = [part for part in SPLIT.split(text) if part]
    if not parts or INCOMPLETE.search(text):
        return None
    route = []
    for part in parts:
        if part in ("归位","复位","回家","回到初始位"):
            route.append("home")
        elif part in ("回来","回去","回到出发位置") and route:
            route.append(context.require_position())
        elif part in OPPOSITE:
            side = route[-1] if route else context.require_position()
            if side not in ("left", "right"):
                raise ValueError("当前不在左侧或右侧。请指定先去哪边。")
            route.append("right" if side=="left" else "left")
        elif match := ITEM.fullmatch(part):
            route.append(pose(match["target"],context))
        elif context.routines:
            # A skill must start at the pose reached by the preceding part.
            predicted = context
            if route:
                predicted = replace(context,position=context.profile.poses[route[-1]])
            action = recall(part.removeprefix("先"),predicted,check_start=active or bool(route))
            if not action:
                return None
            route.extend(action.route)
        else:
            return None
        if not context.profile or route[-1] not in context.profile.poses:
            raise ValueError(f"工位表没有{POSE_LABELS[route[-1]]}。")
        if len(route)>MAX_WAYPOINTS:
            raise ValueError(f"完整动作超过 {MAX_WAYPOINTS} 段，请减少次数。")
    return tuple(route)


def sequence(text, context, *, active=True):
    """Only return complete, named routes. The unchosen branch has no actual start."""
    origin = ORIGIN.match(text)
    if origin:
        name = pose(origin["name"],context)
        if not context.profile or name not in context.profile.poses:
            raise ValueError("指定的出发工位还没有记录。")
        if active and context.require_position()!=name:
            raise ValueError(f"当前不在{POSE_LABELS[name]}，请先核对出发位置。")
        text = text[origin.end():]
    sweep = _sweep(text,context)
    if sweep:
        return sweep
    repeat = REPEAT.search(text)
    if repeat:
        text = text[:repeat.start()]
    route = _parts(text,context,active=active)
    if not route:
        if origin or repeat:
            raise ValueError("无法核对完整路线。请说明每一步和重复次数。")
        return None
    reason = "按指定顺序访问工位。"
    if repeat:
        n = int(repeat["count"].translate(COUNTS))
        if n>1 and active and route[-1]!=context.require_position():
            raise ValueError("重复整套动作时，每轮必须回到出发点。")
        route *= n
        reason = f"整套动作总共 {n} 遍，每遍都回到出发点。"
    return Intent("motion",reason,route)


def choose_branch(yes, no, met, context):
    """Check both branches locally. Only the selected one can become an actual route."""
    def read(value, active):
        if value is None:
            return ()
        value = value.strip(",。;")
        if HOLD.fullmatch(value):
            return ()
        action = sequence(value,context,active=active)
        if not action:
            raise ValueError("条件分支不完整。仅支持已知工位、已学动作或保持不动。")
        if not context.profile or any(name not in context.profile.poses for name in action.route):
            raise ValueError("条件包含未记录的工位。")
        return action.route

    true_route = read(yes,met)
    false_route = read(no,not met)
    return true_route if met else false_route
