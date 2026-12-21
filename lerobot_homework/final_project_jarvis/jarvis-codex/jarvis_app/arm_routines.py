"""Short, local names for previously completed routes. No model, code or raw joint data."""
import re

from .arm_types import COUNTS, NUM, Intent, Routine
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS


MAX_ROUTINES = 8
NAME = r"[\u4e00-\u9fff]{2,8}"
LEARN = re.compile(
    r"(?:请)?(?:帮我)?(?:把|将)?(?:上次|上一轮|刚才|这个|这套|这条|这段|刚刚)(?:的|这个|那套|这套|这条)?"
    r"(?:动作|路线|操作|走法)?(?:记作|记成|记为|记住叫|命名为|起名叫|叫做|就叫|叫)"
    rf"(?P<name>{NAME})"
)
FORGET = re.compile(rf"(?:请)?(?:忘记|忘掉|删除)(?:动作)?(?P<name>{NAME})")
LIST = re.compile(r"(?:你|我)?(?:记住了哪些动作|记住了什么|学会了什么|会哪些动作|有哪些动作|动作列表|列出动作|我的动作)[?]?")
RESERVED = re.compile(
    r"不|没|否|停|取消|退出|清空|复位|归位|动一下|重新|撤|执行|确认|同意|继续|开始|可以|"
    r"原位|准备位|回家|出发点|刚才|重复|之前|另|原路|返回|再来|问|当前|哪里|位置|读|状态|"
    r"开关|解锁|体检|电压|电源|扭矩|夹爪|关节|舵机|负向|正向|回到|步骤|模拟|预览|示教|"
    r"假如|如果|要是|否则|左|右|球|第|次|遍|零|一|二|两|三|四|五|六|七|八|九|十|忘|记|密钥|密码|授权"
)


def recall(text, context, *, check_start=True):
    """Match a complete invocation; an appearance inside ordinary speech is insufficient."""
    for routine in context.routines:
        match = re.fullmatch(
            rf"(?:请|麻烦|帮我|给我)?(?:再)?(?:来个|来|表演|做|走|演示|执行)?(?:一下)?"
            rf"(?:动作)?{re.escape(routine.name)}(?:动作)?(?:(?P<count>{NUM})(?:遍|次|轮)|一下)?(?:吧)?", text)
        if not match:
            continue
        n = int((match["count"] or "1").translate(COUNTS))
        if check_start and context.require_position() != routine.start:
            raise ValueError(f"「{routine.name}」从{POSE_LABELS[routine.start]}开始，请先单独回到该工位。")
        if n > 1 and routine.route[-1] != routine.start:
            raise ValueError("这条路线结束时没有回到起点，不能自动重复。")
        if n * len(routine.route) > MAX_WAYPOINTS:
            raise ValueError(f"重复后超过 {MAX_WAYPOINTS} 段，请减少次数。")
        return Intent("motion", f"按本次会话中已完成的「{routine.name}」规划 {n} 次。",
                      routine.route * n, source="已学路线")
    return None


def routine_intent(text, context):
    if LIST.fullmatch(text):
        if not context.routines:
            return Intent("reply", "还没有记住动作。完成工位路线后可以说「把刚才的动作记成招手」。")
        lines = [f"{r.name}：{' → '.join(POSE_LABELS[p] for p in (r.start,)+r.route)}"
                 for r in context.routines]
        return Intent("reply", "我在本次会话中记住了这些路线。\n" + "\n".join(lines))
    learn = LEARN.fullmatch(text)
    if learn:
        name = learn["name"]
        if RESERVED.search(name):
            raise ValueError("请用简短、独特的中文动作名，例如「招手」或「巡逻」，避免控制词和方向。")
        if context.pending:
            raise ValueError("刚才还有未执行的方案。只能记住已完成的路线，请明确要保存哪次动作。")
        if any(r.name == name for r in context.routines):
            raise ValueError(f"「{name}」已经存在。请换个名字，或先说「忘掉{name}」。")
        if len(context.routines) >= MAX_ROUTINES:
            raise ValueError("本次会话的动作已满，请先忘掉不再使用的动作。")
        last = context.previous()
        if not last.intent.route:
            raise ValueError("只记忆已完成的工位路线，不保存关节步数。")
        routine = Routine(name, context.require_position(last.start), last.intent.route)
        return Intent("learn", f"已在本次会话记住「{name}」。从{POSE_LABELS[routine.start]}出发，"
                      + last.intent.describe() + "。", routine=routine)
    forget = FORGET.fullmatch(text)
    if forget:
        for r in context.routines:
            if r.name == forget["name"]:
                return Intent("forget", f"已忘掉「{r.name}」。", routine=r)
        return Intent("reply","没有找到这个动作。")
    return recall(text, context)
