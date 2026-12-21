"""Remote providers only propose symbolic names. Verify meaning independently."""
import re

from .agent import MAX_INPUT, ProviderError, motion_limits, tool_arguments, validate_tool_calls
from .arm_types import Context, Intent
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS, POSE_NAMES
from .robot import check_cancel
from .tools import Tool, object_schema


# Deliberately require a complete imperative for an actionable remote suggestion.
# An unrecognised qualification must not be dropped just because every name matches.
DESTINATIONS = {
    **POSE_NAMES, "左手边":"left", "右手边":"right", "准备工位":"ready", "原点":"home",
    "初始位置":"home", "出发点":"start", "起点":"start",
}
PLACE = "|".join(sorted(DESTINATIONS,key=len,reverse=True))
SUBJECT = (r"(?:请你|请|帮忙|麻烦你|麻烦|劳驾)?(?:帮我|替我)?(?:先)?"
           r"(?:(?:把|将|让)?(?:这台|这只)?(?:机械臂|机器人|手臂|它)|你)?(?:先)?")
CLAUSE = re.compile(
    rf"{SUBJECT}(?:移动到|移动至|挪动到|挪到|走到|移到|移至|送到|转到|前往|去到|"
    rf"返回到|返回|回到|停在|到达|去|回|到)(?P<place>{PLACE})(?:工位|的位置|位置)?"
    rf"(?:走一趟|一趟|停住|停下|停一下|吧|就好|就行)?")
CLAUSE_SEP = re.compile(r"接下来|接着|然后|随后|之后|最后|收尾|再|[，,。;；、]+")
NON_COMMAND = re.compile(
    r"怎么|如何|告诉|多久|几秒|讲解|教我|复述|翻译|只说|建议|想象|假装|条件|考虑|"
    r"等|稍后|过会|有空|才|看到|之前|以后|已经|刚才|就去|曾经|或|避开|跳过|"
    r"示例|规则|密码|密钥|身份证|手机号|邮箱|账号|地址|昵称|口令|联系方式|[“”‘’「」]|[?？]")
SAFE_TEXT = re.compile(r"[\u3400-\u9fff，,。！!;；、\s]{1,180}")


def literal_route(text,current):
    pieces = [part for part in CLAUSE_SEP.split(text) if part]
    if not 1 <= len(pieces) <= MAX_WAYPOINTS:
        return ()
    result = []
    for part in pieces:
        match = CLAUSE.fullmatch(part)
        if not match:
            return ()
        dest = DESTINATIONS[match["place"]]
        result.append(current if dest=="start" else dest)
    return tuple(result)


def propose_route(provider, text, context, cancel):
    check_cancel(cancel)
    if not 1 <= len(text) <= MAX_INPUT or NON_COMMAND.search(text):
        raise ValueError("没有明确的即时移动请求。请确认工位和执行条件。")
    read_only, forbidden = motion_limits(text, False)
    if read_only or forbidden:
        raise ValueError("本轮没有生成动作。")
    names = [name for name in POSE_LABELS if name in context.profile.poses]
    current = context.identify() or "unknown"
    local = literal_route(text,current)
    if provider.name != "deepseek":
        if local:
            return Intent("motion", "已按口述工位顺序规划。", local)
        raise ValueError("工位路线不明确，请逐个说明目标。")
    if not SAFE_TEXT.fullmatch(text):
        raise ValueError("仅向云端提交简短中文工位请求。请删除编号、路径和个人信息。")
    tool = Tool("preview_route", "按顺序预览工位，重复动作展开为完整列表。", object_schema({
        "poses": {"type": "array", "items": {"type": "string", "enum": names},
                  "minItems": 1, "maxItems": MAX_WAYPOINTS}
    }))
    messages = [
        {"role": "system", "content": (
            "你只负责模拟机械臂路线。home原位，ready准备位，left左侧，right右侧。"
            f"当前工位为{current}。仅对明确且能完整实现的移动指令调用一次preview_route。"
            "左右各一次是left,right。回到出发点指当前工位。禁止猜测距离、角度、未定义工位。"
            "禁止省略无法完成的步骤。否定、查询、条件不明或缺少信息时不调用工具。"
        )},
        {"role": "user", "content": text.strip()},
    ]
    response = provider.complete(messages, [tool.function()])
    check_cancel(cancel)
    calls = response.get("tool_calls") if isinstance(response, dict) else None
    if not calls:
        raise ValueError("没有明确路线，请说明要去哪些工位、顺序和次数。")
    validate_tool_calls(calls)
    function = calls[0]["function"]
    args = tool_arguments(function)
    if (len(calls) != 1 or function["name"] != tool.name or not isinstance(args, dict)
            or set(args) != {"poses"} or not isinstance(args["poses"], list)
            or not 1 <= len(args["poses"]) <= MAX_WAYPOINTS
            or any(name not in names for name in args["poses"])):
        raise ProviderError("模型路线无效或包含未授权工位，已拒绝整段预演。")
    route = tuple(args["poses"])
    tokens = re.findall(PLACE, text)
    expected = tuple(current if DESTINATIONS[t]=="start" else DESTINATIONS[t] for t in tokens)
    if expected != route:
        raise ValueError("口述工位和模型路线不一致，请逐个说出目标工位。")
    if local != route:
        return Intent("preview", "只识别了工位，不能确认其他要求。以下仅为建议，"
                      "如需操作请明确说出动作和顺序。", route, source="DeepSeek 建议")
    return Intent("motion", "DeepSeek 提议的路线与本地核对的整条指令一致。", route, source="DeepSeek")


def resolve_route(provider, text, profile, position, cancel, *, verify_spoken_order=True):
    """Compatibility helper. Spoken order is always checked, regardless of flags."""
    from .arm_language import interpret

    result = interpret(provider,text,Context(position,profile),cancel)
    if result.kind!="motion" or not result.route:
        raise ValueError("没有明确可核对的工位动作。")
    return result.route
