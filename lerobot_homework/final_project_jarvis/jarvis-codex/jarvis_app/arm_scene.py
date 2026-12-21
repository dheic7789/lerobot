"""Explicit visual decisions from verified color names. No image-to-joint conversion."""
import re

from .arm_types import COUNTS, NUM, Intent
from .arm_routines import recall
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS, POSE_NAMES
from .arm_sequences import choose_branch


BALL = r"(?P<color>[红绿蓝])色?的?小?球"
BALL_TEST = re.compile(
    rf"^(?:如果|假如|若|要是)(?:画面里|桌上|图片里)?(?P<verb>有|存在|没有)?{BALL}"
    rf"(?:(?P<op>至少有|至少|超过|少于|正好有|正好|有)(?P<count>{NUM})个"
    rf"|比(?P<other>[红绿蓝])色?的?小?球(?P<cmp>多|少))?[,]?(?:就|则|那么)"
    r"(?P<yes>.+?)(?:[,]?(?:否则|不然)(?P<no>.+))?$"
)
DESTINATION = r"左侧|右侧|左边|右边|原位|准备位"
COUNT_TASK = re.compile(
    rf"(?:图片里|图里|桌上)?(?:有几个|有多少个){BALL},?(?:就|便)"
    rf"(?:(?:去|到|向|往)(?P<target>{DESTINATION})(?:再回来|再返回|往返|来回)"
    rf"|(?:做|表演)?(?P<routine>[\u4e00-\u9fff]{{2,8}}))(?:几次|几趟|多少次)"
)
COLOR_POSE = re.compile(rf"(?P<color>[红绿蓝])色?小?球(?:对应|去|到|回|回到)(?P<dest>{DESTINATION})")
ORDER = re.compile(r"(?:按|按照)?(?:球色|球的)?(?:从)?(?P<direction>左到右|右到左|左往右|右往左)(?:的)?(?:顺序)?(?:走|走一遍|移动|依次移动|访问)(?P<tail>最后回原位)?")


def _count_route(match,context):
    color = match["color"]
    n = context.colors.count(color)
    if not n:
        return Intent("reply",f"图中没有{color}球，不需要运动。")
    if match["target"]:
        start = context.require_position()
        target = POSE_NAMES[match["target"]]
        if target == start:
            return Intent("reply","目标与当前工位相同，无法往返。")
        pattern = (target,start)
        label = f"往返{POSE_LABELS[target]}"
    else:
        label = match["routine"]
        learned = recall(label,context)
        if not learned:
            raise ValueError("请指定已学动作，或者明确说出往返目标。")
        pattern = learned.route
        if pattern[-1] != context.require_position():
            raise ValueError("按数量执行的动作必须回到起点。")
    if n*len(pattern) > MAX_WAYPOINTS:
        raise ValueError("按球数计算的路线超过 12 段，不截断也不执行。")
    return Intent("motion",f"图中有 {n} 个{color}球，{label} {n} 次。",pattern*n,source="图片计数")


def _ordered_route(text,colors):
    clauses = text.split(",")
    order = ORDER.fullmatch(clauses[-1])
    if not order or len(clauses)<2:
        return None
    mapping = {}
    for clause in clauses[:-1]:
        pair = COLOR_POSE.fullmatch(clause)
        if not pair or pair["color"] in mapping:
            raise ValueError("每种颜色只指定一次工位，例如「红球去左边，蓝球去右边，按从左到右走一遍」。")
        mapping[pair["color"]] = POSE_NAMES[pair["dest"]]
    missing = [c for c in "红绿蓝" if c in colors and c not in mapping]
    if missing:
        raise ValueError("还缺少" + "、".join(missing) + "球对应的工位。")
    ordered = colors if order["direction"].startswith("左") else colors[::-1]
    route = tuple(mapping[c] for c in ordered)
    if order["tail"]:
        route += ("home",)
    return Intent("motion","依次读取" + "、".join(ordered) + "。连续相同工位只到访一次。",
                  route,source="球色顺序")


def ball_intent(text, context):
    if "球" not in text:
        return None
    colors = context.colors
    if not colors:
        return Intent("reply", "没有已确认的球色。请先载入本地图片并核对识别结果。")
    if len(colors) > 12 or any(c not in ("红", "绿", "蓝") for c in colors):
        raise ValueError("本次球色数据无效。")
    count_task = COUNT_TASK.fullmatch(text)
    if count_task:
        return _count_route(count_task,context)
    ordered = _ordered_route(text,colors)
    if ordered:
        return ordered
    match = BALL_TEST.fullmatch(text)
    if match is None:
        if re.fullmatch(r"(?:看看|数数|报告|告诉我|图里|桌上|图片里|画面里)?(?:有|一共)?(?:多少|几个|哪些颜色的?|什么颜色的?)?(?:个)?[红绿蓝]?色?小?球(?:有几个|有多少个|多少个|的顺序|的颜色)?[?]?", text):
            return Intent("reply", "本次图片从左到右为" + "、".join(colors) + "。" +
                          "，".join(f"{c}球 {colors.count(c)} 个" for c in "红绿蓝") + "。")
        raise ValueError("图片只能用于计数和选择已知工位。例「如果红球比蓝球多就去左边，否则去右边」。")
    count = colors.count(match["color"])
    why = f"图片中{match['color']}球 {count} 个"
    if match["op"] or match["other"]:
        if match["verb"]:
            raise ValueError("球色条件有歧义，请只使用一次比较。")
        if match["other"]:
            n = colors.count(match["other"])
            why += f"，{match['other']}球 {n} 个"
            met = count > n if match["cmp"] == "多" else count < n
        else:
            n = int(match["count"].translate(COUNTS))
            met = {"至少有": count >= n, "至少": count >= n, "超过": count > n,
                   "少于": count < n, "正好有": count == n, "正好": count == n, "有": count == n}[match["op"]]
    elif match["verb"]:
        met = count == 0 if match["verb"] == "没有" else count > 0
    else:
        raise ValueError("请说明判断球是否存在，还是比较数量。")
    why += f"，条件{'成立' if met else '不成立'}。"
    route = choose_branch(match["yes"],match["no"],met,context)
    return Intent("motion", why, route, source="图片计数") if route else Intent("reply", why + "保持当前位置。")
