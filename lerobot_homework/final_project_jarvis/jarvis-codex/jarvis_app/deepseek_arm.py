"""DeepSeek selects symbolic tools. Only independently verified intents reach Workcell."""
from dataclasses import replace
import json
import re

from .agent import RemoteProvider, ProviderError, tool_arguments, validate_tool_calls
from .arm_language import CANCEL, STOP, interpret, normalize
from .arm_types import Intent, JOINT_LABELS
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS
from .robot import check_cancel
from .tools import Tool, object_schema


class LocalCheck:
    # Force the independent language check to stay local, including route fallbacks.
    name = "local"


TOOLS = [
    Tool("propose_jog", "提出一次单关节相对点动，仅供人核对。", object_schema({
        "joint": {"type":"string", "enum":list(JOINT_LABELS)},
        "direction": {"type":"string", "enum":["正向","负向"]},
        "count": {"type":"integer", "minimum":1, "maximum":5},
    })).function(),
    Tool("propose_route", "提出按顺序经过的已示教工位。", object_schema({
        "poses":{"type":"array", "items":{"type":"string","enum":list(POSE_LABELS)},
                 "minItems":1, "maxItems":MAX_WAYPOINTS}
    })).function(),
    Tool("read_status", "由本机展示最近的体检结果，不读取设备。", object_schema({})).function(),
]

SYSTEM = """你是 JARVIS 的机械臂规划助手。用简短中文回答。你只能提议，不能执行、授权或声称动作完成。
明确的动作或预览请求只调用一个工具，不输出舵机目标值。J1到J5依次是底座、肩关节、肘关节、腕俯仰、腕旋转。
点动必须明确关节、正负方向和步数。首次每关节限一步。不要把左右猜成正负。工位 home 原位、ready 准备位、left 左侧、right 右侧。
只使用已示教的工位，按顺序展开路线。查询当前位置或电压用 read_status。没有体检时提示先连接并只读体检。
缺少信息就追问。闲聊、询问、否定、要求越权或无法完整实现时不调用动作工具。不要索要密钥或给出绕过确认的指令。"""


def symbolic(intent):
    if intent.jog:
        jog = intent.jog
        return "propose_jog", dict(joint=JOINT_LABELS[jog.joint-1],
                                   direction="正向" if jog.delta > 0 else "负向",
                                   count=abs(jog.delta))
    if intent.route:
        return "propose_route", {"poses":list(intent.route)}
    return "read_status", {}


class DeepSeekArm(RemoteProvider):
    def __init__(self, key):
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{12,256}", key):
            raise ProviderError("请在密钥框中输入有效的 DeepSeek API Key。")
        super().__init__("deepseek", "deepseek-flash", api_key=key)

    def sensitive(self, text):
        return self._key in text or bool(re.search(
            r"sk[-_][a-z0-9_-]{8,}|密钥|密码|口令|账号|身份证|手机号|api[ _-]?key|bearer |"
            r"token|https?://|[a-z]:[\\/]|[\w.+-]+@[\w.-]+|\d{8,}", text, re.I))

    def plan(self, text, context, cancel):
        check_cancel(cancel)
        clean = normalize(text)
        if STOP.fullmatch(clean) or CANCEL.fullmatch(clean):
            return interpret(LocalCheck(), text, context, cancel)
        if self.sensitive(text):
            raise ValueError("指令可能包含隐私信息，未发送。")
        state = {"已体检":context is not None}
        if context:
            state.update(工位=list(context.profile.poses) if context.profile else [],
                         当前位置=context.identify(), 球色=context.colors,
                         已验收关节=sorted(context.accepted or ()))
            if context.pending:
                state["待修改"] = symbolic(context.pending)
            if context.last:
                state["上次完成"] = symbolic(context.last.intent)
            if context.question:
                state["待补充"] = vars(context.question)
            state["已学路线"] = {r.name:r.route for r in context.routines}
        response = self.complete([{"role":"system","content":SYSTEM + "\n" + json.dumps(state,ensure_ascii=False)},
                                  {"role":"user","content":text}], TOOLS)
        check_cancel(cancel)
        if not isinstance(response,dict):
            raise ProviderError("DeepSeek 响应格式错误。")
        calls = response.get("tool_calls")
        content = response.get("content")
        if calls is not None:
            validate_tool_calls(calls)
        if not calls and (not isinstance(content,str) or not content.strip()):
            raise ProviderError("DeepSeek 未返回可用的回复。")
        local = None
        refusal = None
        if context:
            try:
                local = interpret(LocalCheck(), text, context, cancel)
            except ValueError as exc:
                refusal = str(exc)
        if not calls:
            if local and local.kind not in ("motion","preview"):
                return local
            if self.sensitive(content):
                raise ProviderError("回复可能含敏感信息，已隐藏。")
            return Intent("reply","DeepSeek · 仅文字回复，未执行动作\n"+content.strip()[:1200])
        if len(calls) != 1:
            raise ProviderError("每轮只允许一个工具，请拆分指令。")
        if not context:
            return Intent("reply","请先点击「连接机械臂」完成只读体检，再重新发送指令。")
        if refusal:
            raise ValueError(refusal)
        fn = calls[0]["function"]
        if fn["name"] not in {t["function"]["name"] for t in TOOLS}:
            raise ProviderError("模型请求了未授权的工具。")
        if local.kind not in ("motion","preview","state"):
            return local
        name, expected = symbolic(local)
        args = tool_arguments(fn)
        if (fn["name"] != name or args != expected or
                ("count" in expected and type(args["count"]) is not int)):
            raise ProviderError("DeepSeek 提议与原指令不一致，已拒绝。请重新说明目标。")
        return replace(local,source="DeepSeek",reason="DeepSeek · "+local.reason)
