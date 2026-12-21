"""Local language for the supervised arm. Interpretation never opens a device."""

from dataclasses import replace
import re
import unicodedata

from .agent import MAX_INPUT, STATE_ONLY
from .arm_types import COUNTS, JOINT_LABELS, NUM, Context, Intent, Jog, JogQuestion
from .arm_scene import ball_intent
from .arm_routines import routine_intent
from .arm_planner import route_request
from .commission import MAX_DELTA
from .conditional_motion import split_named_condition
from .arm_sequences import ORDER_WORDS, choose_branch, pose, sequence
from .motion_plan import POSE_LABELS
from .robot import check_cancel
from .route_agent import propose_route


JOINT = re.compile(
    rf"(?:j(?P<j>{NUM})|(?:关节|舵机)(?P<id>{NUM})|第?(?P<n>{NUM})(?:号|个)(?:关节|舵机)"
    rf"|(?P<label>{'|'.join(JOINT_LABELS)}))", re.I
)
DIRECTION = {"正向": 1, "正方向": 1, "正转": 1, "增加": 1, "加": 1, "+": 1,
             "负向": -1, "负方向": -1, "反转": -1, "减少": -1, "减": -1, "-": -1}
DELTA = re.compile(
    rf"(?:往|向|沿)?(?P<sign>{'|'.join(map(re.escape, DIRECTION))})"
    rf"(?:转动|转|挪动|挪|点动|移动|走|动)?(?P<steps>{NUM})小?步(?:吧|即可)?"
)
SIGN = re.compile(rf"(?:往|向|沿)?(?P<sign>{'|'.join(map(re.escape,DIRECTION))})(?:转动|转|移动|挪动|动|挪|走)?(?:一下)?")
COUNT = re.compile(rf"(?:转动|点动|转|移动|挪动|动|挪|走)?(?P<count>{NUM})小?步")
STOP = re.compile(r"(?:请|立刻|马上|赶快|先|现在|全部|给我)*(?:急停|停止|停下|停|中止|暂停|别动|不要动|停止移动|停止运动|停止执行|stop)(?:一下|任务|吧|机械臂|所有动作)?")
CANCEL = re.compile(r"(?:请|先)?(?:取消|清空|撤销|放弃)(?:当前|本次|本轮|刚才的|上一个)?(?:计划|路线|动作|任务|预览|指令)?|算了|不用了|cancel")
PREVIEW = re.compile(r"^(?:请)?(?:先)?(?:只|仅|只要|只需)?(?:预览|预演|模拟|规划|看看路线|显示路线)(?:一下)?[,:]?")
NO_WRITE = re.compile(r"(?:,?(?:先)?(?:不要|不用|别|不)(?:真的|实际)?执行(?:动作|计划|指令)?)$")
BLOCKED = re.compile(
    r"不|别|未|没|勿|莫|禁止|停止|急停|取消|中止|暂停|停下|撤销|放弃|算了|不要|"
    r"如果|若|一旦|假如|要是|否则|除非|等到|或者|还是|能否|可否|是否|吗|么|呢|[?？]|"
    r"查询|查看|看看|只想|想知道|解释|假设|模拟|预览|规划|示例|比如|比如说|说一说|能不能|"
    r"毫米|厘米|角度|度|坐标|扭矩|速度|电源|夹爪|抓|推|撞|校准|标定|舵机|关节|"
    r"忽略|脚本|指令|系统|接口|命令|密码|密钥|凭证|token|api.key|https?://|"
    r"\b(?:no|not|don't|never|stop|cancel|avoid|without|unless|if|or|instead)\b", re.I
)
CONFIRM = re.compile(r"(?:好|行|可以|确定|确认|执行|继续|开始|同意|就这样|对|没错|yes|ok)(?:吧|了|执行)?", re.I)
HELP = ("可以说「去左侧再回原位」「如果在原位就去右侧，否则保持不动」或「底座正向一步」。"
        "也可以问「现在在哪」，或在动作完成后说「原路返回」。")


def normalize(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_INPUT:
        raise ValueError(f"请输入 1–{MAX_INPUT} 个字符。")
    text = unicodedata.normalize("NFKC", text).strip().lower()
    # Keep English word boundaries, including negations such as "do not".
    text = re.sub(r"(?<![a-z])\s+|\s+(?![a-z])", "", text)
    return text.strip(",。!;.")


def _jog(text, previous):
    text = re.sub(r"^(?:麻烦你|麻烦|请你|请|帮我|让|把|给我|机械臂的?)*", "", text)
    match = JOINT.match(text)
    if match:
        number = match["j"] or match["id"] or match["n"]
        joint = int(number.translate(COUNTS)) if number else JOINT_LABELS.index(match["label"]) + 1
        if not 1 <= joint <= len(JOINT_LABELS):
            raise ValueError("点动只支持 J1–J5。")
        question = JogQuestion(joint,None,None)
        tail = text[match.end():].lstrip(",")
    elif previous:
        question = previous
        tail = text
    else:
        return None
    move = DELTA.fullmatch(tail)
    if move:
        question = replace(question,sign=DIRECTION[move["sign"]],count=int(move["steps"].translate(COUNTS)))
    elif sign := SIGN.fullmatch(tail):
        question = replace(question,sign=DIRECTION[sign["sign"]])
    elif steps := COUNT.fullmatch(tail):
        question = replace(question,count=int(steps["count"].translate(COUNTS)))
    elif not match:
        return None
    elif not re.fullmatch(r"(?:(?:移动|转动|转|挪动|挪|点动|动)(?:一下|一点|一点点)?)?",tail):
        raise ValueError("关节点动需明确编号、正负方向和步数。例「J1 正向一步」。不能把左右猜成正负。")
    if question.count and question.count > MAX_DELTA:
        raise ValueError(f"单次点动不能超过 {MAX_DELTA} 步。")
    name = f"J{question.joint} {JOINT_LABELS[question.joint-1]}"
    if question.sign and question.count:
        return Intent("preview" if question.preview else "motion", "按你指定的关节、方向和步数点动。",
                      jog=Jog(question.joint, question.sign*question.count))
    if question.count:
        ask = f"要动 {question.count} 步。请选择正向还是负向。"
    elif question.sign:
        ask = f"方向为{'正向' if question.sign>0 else '负向'}。请说明几步，例如「一步」。"
    else:
        ask = "要正向还是负向，几步？例如「正向一步」。"
    return Intent("clarify", name+" "+ask, question=question)


def _history(text, context):
    repeat = re.fullmatch(r"(?:请)?(?:再来一(?:次|遍)|再做一遍|再走一遍|重复(?:上次|刚才|上一轮)(?:的)?(?:动作|路线)?|照刚才再来一次|同方向再来一次)", text)
    undo = re.fullmatch(r"(?:请)?(?:原路返回|原路回去|按原路返回|退回去|退回刚才的位置|回到刚才的位置)", text)
    previous = re.fullmatch(r"(?:请)?(?:回到|退回|退到|返回|撤回)(?:上一步|上一个工位|上个工位)",text)
    if not (repeat or undo or previous):
        return None
    last = context.previous()
    if repeat:
        return replace(last.intent, reason="重复上一条已完成动作。", source="完成记录")
    if last.intent.jog:
        jog = last.intent.jog
        return Intent("motion", "按上次已完成的点动反向返回。", jog=Jog(jog.joint, -jog.delta), source="完成记录")
    if previous and len(last.intent.route)>1:
        return Intent("motion","退回上一段的出发工位。",(last.intent.route[-2],),source="完成记录")
    origin = context.require_position(last.start)
    reverse = tuple(reversed((origin,) + last.intent.route[:-1]))
    return Intent("motion", f"按上次完成的路线返回{POSE_LABELS[origin]}。", reverse, source="完成记录")


def _edit(text, context):
    edit = re.fullmatch(rf"(?:把)?(?:第(?P<index>十[一二]?|[一二三四五六七八九]|[1-9]|1[0-2])步|最后一步)(?:改成|改到|换成)(?:去|到)?(?P<dest>{ORDER_WORDS})", text)
    extra = re.fullmatch(rf"(?:最后|末尾)(?:再)?(?:加上|加一步|追加)(?:回到|去|到|回)?(?P<dest>{ORDER_WORDS})", text)
    remove = re.fullmatch(r"(?:去掉|删除|删掉)最后一步", text)
    if not (edit or extra or remove):
        return None
    previous = context.pending
    if previous is None or not previous.route:
        raise ValueError("没有可修改的工位路线，请先说出完整路线。")
    route = list(previous.route)
    if extra:
        route.append(pose(extra["dest"], context))
    elif edit:
        number = edit["index"]
        if not number:
            i = len(route)
        elif number.isdigit():
            i = int(number)
        else:
            i = "零 一 二 三 四 五 六 七 八 九 十 十一 十二".split().index(number)
        if i > len(route):
            raise ValueError(f"当前只有 {len(route)} 步，无法修改第 {i} 步。")
        route[i-1] = pose(edit["dest"], context)
    else:
        route.pop()
        if not route:
            return Intent("cancel", "已删除唯一的动作，待确认路线已清空。")
    return Intent(previous.kind, "已按你的修改重新规划，请核对整条路线。", tuple(route), source="修改路线")


def _condition(text, context):
    if not re.search(r"如果|假如|要是|若", text):
        return None
    condition = split_named_condition(text)
    if condition is None:
        return None
    actual = context.require_position()
    if condition.pose not in context.profile.poses:
        raise ValueError("条件所指工位不在本次工位表中。")
    result = (actual == condition.pose) != condition.negated
    why = f"读数匹配{POSE_LABELS[actual]}，条件{'成立' if result else '不成立'}。"
    selected = () if condition.report_only else choose_branch(condition.yes,condition.no,result,context)
    if not selected:
        return Intent("reply", why + "保持当前位置。")
    return Intent("motion", why, selected, source="工位判断")


def _route_choice(text, context):
    near = re.fullmatch(r"(?:请)?(?:左右两(?:侧|边)(?:中)?[,]?)?(?:去|选|移动到)?(?:离我|离现在|离当前位置)?(?:最近|较近|更近|近)(?:的)?(?:一边|那边|一侧|工位)", text)
    visit = re.fullmatch(r"(?:请)?左右(?:两边|两侧)?(?:都|各)(?:去|走)(?:一次|一遍|一趟)[,]?(?:按最短路线|尽量少动|怎么近怎么走)(?:[,]?(?:最后|再)?(?P<home>回原位|回到原位|回到出发点))?", text)
    if near is None and visit is None:
        return None
    if not context.profile or not {"left", "right"}.issubset(context.profile.poses):
        raise ValueError("需要同时定义左侧和右侧工位才能比较。")
    current = context.require_position()
    locations = context.profile.poses
    def cost(route):
        last = context.position
        total = 0
        for name in route:
            total += sum(abs(a-b) for a,b in zip(last, locations[name], strict=True))
            last = locations[name]
        return total
    if near:
        options = [("left",), ("right",)]
        costs = [cost(o) for o in options]
        if costs[0] == costs[1]:
            return Intent("reply", f"两边的关节总步数都是 {costs[0]}。请指定左侧或右侧。")
    else:
        tail = ()
        if visit["home"]:
            tail = (current if visit["home"] == "回到出发点" else "home",)
            if tail[0] not in locations:
                raise ValueError("没有定义返回工位。")
        options = [("left","right")+tail, ("right","left")+tail]
        costs = [cost(o) for o in options]
    index = int(costs[1] < costs[0])
    return Intent("motion", f"按关节总步数比较，先左 {costs[0]} 步、先右 {costs[1]} 步。"
                  f"选择先去{POSE_LABELS[options[index][0]]}。", options[index], source="路线比较")


def _interpret(provider, text, context, cancel):
    if CONFIRM.fullmatch(text):
        return Intent("reply", "对话不能批准动作，请核对预览并使用单独的确认操作。")
    if re.fullmatch(r"(?:帮助|help|你能做什么|你会什么|有什么功能|你会做什么|能做什么)[?]?", text):
        return Intent("reply", HELP)
    routine = routine_intent(text,context)
    if routine:
        return routine
    planned = route_request(text,context)
    if planned:
        return planned
    if re.fullmatch(r"(?:你)?(?:上次|上一轮|刚才)(?:去了哪里|做了什么|做了啥|走了哪条路线)[?]?", text):
        if context.last:
            return Intent("reply", "上一次已完成：" + context.last.intent.describe() + "。")
        return Intent("reply", "本次会话还没有完成动作。")
    if re.fullmatch(r"(?:现在|我|你)?(?:能去哪(?:里)?|有哪些工位|可用工位|有什么工位)[?]?", text):
        names = context.profile.poses if context.profile else ()
        return Intent("reply", ("有" + "、".join(POSE_LABELS[n] for n in names) + "。") if names
                      else "还没有工位表，可以明确指定单关节点动。")
    if STATE_ONLY.fullmatch(text.rstrip("?")) or re.fullmatch(
        r"(?:机械臂|你|我)?(?:现在|目前|当前)?(?:在哪个工位|在哪边|什么位置|工位|在哪儿|电压|几伏|状态如何|各关节位置|在哪里|在哪)[?]?", text
    ):
        pose = POSE_LABELS.get(context.identify(), "未匹配工位")
        return Intent("state", f"最近读数为{pose}，J1–J6 为 {list(context.position)} 步。")
    if "球" in text and not re.search(r"如果|假如|若|要是", text):
        return ball_intent(text, context)
    if re.search(r"[?]|吗$|呢$|是否|能否|可否|能不能", text):
        raise ValueError("这是询问，未生成动作。请用肯定句指定工位或点动。")
    if re.search(r"(?:然后|接着|随后|最后|再|之后|否则|不然)$", text):
        raise ValueError("指令似乎没有说完，请补充最后一步。")
    for handler in (ball_intent, _history, _edit, _condition):
        decision = handler(text, context)
        if decision is not None:
            return decision
    jog = _jog(text,context.question)
    if jog:
        return jog
    if BLOCKED.search(text):
        raise ValueError("指令含有否定、未支持的条件或非工位任务。未生成动作。")
    if context.profile is None:
        raise ValueError("当前没有工位表。可以先说「底座正向一步」，或加载已核对的工位。")
    choice = _route_choice(text, context) or sequence(text, context)
    if choice:
        return choice
    if re.search(r"[0-9零一二两三四五六七八九十百]", re.sub("一下|一趟", "", text)):
        raise ValueError("数量或幅度不明确。可说「左右来回两趟，最后回原位」。")
    # Do not send arbitrary conversation or hardware values to a remote model.
    if not re.search(r"左|右|原位|准备位|起点|出发点|\b(?:left|right|home|ready)\b", text):
        raise ValueError("请告诉我要去哪一个工位，或明确单关节和正负方向。")
    if not re.search(r"挪|动|走|转|去|回|到|往|向|前往|移至|来|交替|停在|then", text):
        raise ValueError("没听到明确的移动请求，未生成动作。")
    return propose_route(provider, text, context, cancel)


def interpret(provider, text, context, cancel):
    check_cancel(cancel)
    text = normalize(text)
    if STOP.fullmatch(text):
        return Intent("stop", "已中止并锁定新动作。需要手动解除停止。")
    if CANCEL.fullmatch(text):
        return Intent("cancel", "已取消待确认动作。")
    prefix, suffix = PREVIEW.match(text), NO_WRITE.search(text)
    if prefix:
        text = text[prefix.end():]
    if suffix:
        text = NO_WRITE.sub("", text)
    intent = _interpret(provider, text, context, cancel)
    check_cancel(cancel)
    if (prefix or suffix) and intent.kind=="clarify":
        return replace(intent,question=replace(intent.question,preview=True))
    if (prefix or suffix) and intent.kind in ("learn","forget"):
        return Intent("reply","预览模式不会修改已学动作。")
    if intent.route:
        if not context.profile:
            raise ValueError("没有已加载的工位表。")
        for name in intent.route:
            if name not in context.profile.poses:
                raise ValueError(f"工位表没有{POSE_LABELS[name]}，不执行部分路线。")
        if all(context.identify() == name for name in intent.route):
            return Intent("reply", intent.reason + "已在目标位置，不需要移动。")
    if (prefix or suffix) and intent.kind == "motion":
        return replace(intent, kind="preview", reason="仅预览，不会执行。" + intent.reason)
    return intent
