"""本地 Mock 和可配置的外部模型共享 Function Calling 回填环。"""

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from threading import Event
from typing import Protocol

from .conditional_motion import parse_named_condition
from .robot import POSES_MM, SOFTWARE_STOP_HINT, WORKSPACE_MM, check_cancel
from .tools import Registry
from .strict_json import decode

PROJECT = Path(__file__).resolve().parents[1]
MAX_INPUT = 2000
MOTION_REQUEST = re.compile(
    r"移动到|移动|移到|挪到|挪|回到|返回|归位|复位|回原位|前往|去|(?:向|往|朝|到)[左右]|到(?:准备(?:工位|位)|原位)"
)
SEQUENCE_CONNECTOR = re.compile(r"然后|接着|随后|接下来|最后|收尾|[，,、；;]\s*再")
CONDITIONAL_SEQUENCE = re.compile(r"如果|假如|若|要是|否则|除非")
ENGLISH_POSE_SEQUENCE = re.compile(
    r"(?:left|right|home|ready)(?:\s+(?:then|and)\s+(?:left|right|home|ready))*[.!]?", re.IGNORECASE,
)
CONTEXTUAL_RETURN = re.compile(r"回[^，,。；;]{0,8}(?:起点|出发|刚才|本轮开始|上一轮|之前的位置)")
PREVIOUS_CONTEXT = re.compile(r"上一轮|上轮|上次|前一轮|刚才|之前")
MOTION_CLAIM = re.compile(
    r"(?:已(?:经)?|成功).{0,10}(?:移动|回到|返回|到达|归位)|"
    r"(?:到达|移动|返回)后的?(?:坐标|位置)\s*[:：]"
)
MOTION_TOOLS = {"move_pose", "move_xyz"}
CLARIFY_MOTION = "clarify_motion"
MOTION_NEGATION = r"不要|不许|不得|不能|不用|不必|无需|不允许|禁止|别|不"
NEGATIVE_MOTION_PREFIX = re.compile(rf"(?:{MOTION_NEGATION})(?:再|先)?$")
STATE_ONLY = re.compile(
    r"(?:请问|请|麻烦你)?(?:先)?(?:保持不动|别动|不要移动)?(?:只(?:用一句话)?|直接)?"
    r"(?:告诉我|(?:帮我)?(?:查(?:查|一下)|看(?:看|一下))|查看|查询|报告|读取|报一下|我想知道)?"
    r"(?:模拟)?(?:机械臂|你|它)?(?:的)?(?:现在|当前|目前|此刻)?(?:的)?"
    r"(?:坐标|位置|状态|在哪(?:里|儿)?|在什么位置|在什么地方)(?:是多少|怎么样|如何|吗|呢)?|status",
    re.IGNORECASE,
)
HOLD_POSITION = re.compile(
    rf"(?:请|先|本轮|这轮|这次|全程|模拟|机械臂)*(?:保持(?:原地|不动|当前位置)|停在当前位置|"
    rf"(?:{MOTION_NEGATION})(?:再|先)?(?:做|执行|进行)?(?:任何)?(?:移动|运动|动|挪动|动作)(?:机械臂)?)"
    r"|(?:don['’]tmove|donotmove|staystill)", re.IGNORECASE,
)
PLAN_ONLY = re.compile(
    r"(?:请|本轮|这次|先)*只(?:需|要)?(?:规划|解释|说明|描述|列出|写出|给出|提供|"
    r"给我(?:一份|一个|个)?(?:方案|路线|步骤)|"
    r"(?:告诉我|说说)(?:怎么|如何|怎样))"
)
NO_EXECUTION = re.compile(
    rf"(?:请|本轮|这次)*(?:{MOTION_NEGATION})(?:实际|真的|现在)?执行(?:任何)?(?:动作|移动|计划|指令|操作)?"
)
PROHIBITED_POSE = re.compile(
    rf"(?:请)?(?:{MOTION_NEGATION})(?:再|先)?(?:"
    r"(?P<home>回到?原位|返回原位|归位|复位|回家)|"
    r"(?:朝|向|往|移动到|移到|挪到|去|到)(?:(?P<left>左(?:侧|手边|边)?)|"
    r"(?P<right>右(?:侧|手边|边)?)|(?P<ready>准备(?:工位|位)))(?:移动|动|停住)?)"
)


class ProviderError(RuntimeError):
    pass


class Provider(Protocol):
    name: str

    def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...


def settings():
    names = {
        "JARVIS_PROVIDER", "JARVIS_MODEL", "JARVIS_ASR", "JARVIS_TTS",
        "JARVIS_LANGUAGE", "JARVIS_VOSK_MODEL", "JARVIS_PIPER_MODEL", "JARVIS_WHISPER_MODEL",
    }
    path = PROJECT / ".env"
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() in names:
                values[key.strip()] = value.strip().strip("'\042")
    return {**values, **{key: os.environ[key] for key in names if key in os.environ}}


def has_positive_motion_request(text):
    return any(
        not NEGATIVE_MOTION_PREFIX.search(text[:match.start()].rstrip())
        for match in MOTION_REQUEST.finditer(text)
    )


def motion_limits(text, state_query):
    if state_query:
        return True, set()
    sentences = re.split(r"[，,。；;！？?!]", re.sub(r"\s+", "", text))
    if any(PLAN_ONLY.match(sentence) for sentence in sentences) and not any(
        has_positive_motion_request(sentence) for sentence in sentences if not PLAN_ONLY.match(sentence)
    ):
        return True, set()
    if CONDITIONAL_SEQUENCE.search(text):
        return False, set()
    clauses = [clause for sentence in sentences for clause in sentence.split("、")]
    if any(NO_EXECUTION.fullmatch(clause) for clause in clauses):
        return True, set()
    holds = [clause for clause in clauses if HOLD_POSITION.fullmatch(clause)]
    prohibited = {match.lastgroup for clause in clauses if (match := PROHIBITED_POSE.fullmatch(clause))}
    whole_turn = any(re.search(r"本轮|这轮|这次|全程|任何", clause) for clause in holds)
    read_only = whole_turn or (bool(holds or prohibited) and not has_positive_motion_request(text))
    return read_only, prohibited


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_chat(opener, url, payload, authorization, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {authorization}"},
    )
    try:
        with opener.open(request, timeout=timeout) as reply:
            body = reply.read(1024 * 1024 + 1)
            if len(body) > 1024 * 1024:
                raise ProviderError("模型响应过大")
            return decode(body)["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        raise ProviderError(f"模型服务返回 HTTP {error.code}") from None
    except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
        raise ProviderError("无法完成模型请求或服务响应格式错误") from None


class RemoteProvider:
    ENDPOINTS = {
        "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY"),
        "gemini": (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "GEMINI_API_KEY",
        ),
    }

    def __init__(self, name, model, *, api_key=None):
        self.name = name
        self.url, key_name = self.ENDPOINTS[name]
        self.supports_piano_demo = name == "deepseek"
        self.verify_motion_replies = name == "deepseek"
        self._key = (os.environ.get(key_name, "") if api_key is None else api_key).strip()
        if not model or not self._key:
            raise ProviderError(f"请配置 JARVIS_MODEL 及本机环境变量 {key_name}")
        self.model = model
        self._opener = urllib.request.build_opener(NoRedirect())

    def complete(self, messages, tools):
        payload = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto"}
        if self.name == "deepseek":
            payload["thinking"] = {"type": "disabled"}
        return request_chat(self._opener, self.url, payload, self._key, timeout=18)


class MockProvider:
    name = "mock"
    TRADITIONAL = str.maketrans("後邊動狀態歸復準備別轉", "后边动状态归复准备别转")
    HOME = r"回[^不别左右，。！？]{0,2}(?:原位|起点|初始位置)|回家|归位|复位|\bhome\b"
    POSE = re.compile(rf"(?P<home>{HOME})|(?P<left>左|\bleft\b)|(?P<right>右|\bright\b)|(?P<ready>准备|\bready\b)")

    @classmethod
    def _plan(cls, text):
        plan = []
        unclear = []
        parts = re.split(r"然后|接着|随后|接下来|最后|再|[，,。；;！？?!、]|\bthen\b|\band\b", text)
        parts = [part.strip() for part in parts if part.strip()]
        for step, part in enumerate(parts, start=1):
            if part in {"你好", "您好", "请", "麻烦你", "谢谢"}:
                continue
            xyz = re.search(r"x\s*[=：:]?\s*(-?\d+)\s+y\s*[=：:]?\s*(-?\d+)\s+z\s*[=：:]?\s*(-?\d+)", part)
            if xyz:
                plan.append(("move_xyz", dict(zip("xyz", map(int, xyz.groups())))))
                continue
            if re.search(r"状态|位置|\bstatus\b", part) and not re.search(cls.HOME, part):
                plan.append(("robot_state", {}))
                continue
            poses = cls.POSE.finditer(part)
            previous_pose = None
            for pose in poses:
                if pose.lastgroup != previous_pose:
                    plan.append(("move_pose", {"pose": pose.lastgroup}))
                    previous_pose = pose.lastgroup
            if previous_pose is None:
                unclear.append(step)
        return plan, unclear

    def complete(self, messages, tools):
        turn_start = max((index for index, message in enumerate(messages) if message["role"] == "user"), default=-1)
        if turn_start == -1:
            return {"content": "请先输入一条指令。"}
        current = messages[turn_start:]
        if len(current) > 1:
            results = [json.loads(item["content"]) for item in current if item["role"] == "tool"]
            issues = [item["error"]["message"] for item in results if not item["ok"]]
            if issues:
                return {"content": "本轮有操作失败：" + "、".join(issues)}
            data = results[-1]["data"]
            position = data.get("xyz_mm")
            detail = f" 当前 XYZ（毫米）为 {list(position.values())}。" if position else ""
            return {"content": f"已完成 {len(results)} 项工具操作。{detail}"}
        text = current[0]["content"].lower().translate(self.TRADITIONAL)
        text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        if re.search(r"别|回不|不(?:要|用|许|可以|动|回|去|向|往|移动|转)|取消|停止|急停|\bstop\b|\bnot\b|don.t", text):
            return {"content": "本轮未执行动作。需要中止正在运行的任务时，请点击「中止任务」。"}
        if re.search(r"还是|或者|或是|哪边|\bor\b", text):
            return {"content": "请确认要执行的动作和顺序。"}
        allowed = {tool["function"]["name"] for tool in tools}
        requested, unclear = self._plan(text)
        plan = [(name, args) for name, args in requested if name in allowed]
        if not plan:
            return {"content": "可以说「先去左边，然后去右边，最后回原位」或「查看状态」。"}
        if unclear and any(name.startswith("move_") for name, _ in plan):
            steps = "、".join(map(str, unclear))
            return {"content": f"第 {steps} 步指令不清楚，本轮暂停。请重说完整指令。"}
        return {"tool_calls": [
            {"id": f"mock-{index}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for index, (name, args) in enumerate(plan)
        ]}


def provider_for(config):
    name = config.get("JARVIS_PROVIDER", "mock").lower()
    if name == "mock":
        return MockProvider()
    if name in RemoteProvider.ENDPOINTS:
        return RemoteProvider(name, config.get("JARVIS_MODEL"))
    raise ProviderError("模型模式应为 mock、deepseek 或 gemini")


def load_skills(path=PROJECT / "skills"):
    snippets = []
    for file in sorted(path.glob("*/SKILL.md")):
        if file.is_symlink() or not file.resolve().is_relative_to(path.resolve()):
            continue
        if file.stat().st_size > 8000:
            raise ValueError("SKILL.md 超出 8 KB")
        snippets.append(file.read_text(encoding="utf-8"))
    return "\n\n".join(snippets)


class Agent:
    def __init__(self, provider: Provider, registry: Registry, skills=None):
        self.provider = provider
        self.registry = registry
        self.skills = load_skills() if skills is None else skills

    def run(self, text, cancel=None, history=()):
        cancel = cancel if cancel is not None else Event()
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_INPUT:
            raise ProviderError(f"请输入 1–{MAX_INPUT} 个字符")
        check_cancel(cancel)
        normalized = re.sub(r"[\s，,。！？?!；;]", "", text)
        state_query = STATE_ONLY.fullmatch(normalized) is not None
        read_only, prohibited = motion_limits(text, state_query)
        controller = self.registry.robot
        mock_mode = controller.backend.mode == "mock"
        software_stopped = mock_mode and controller.software_stopped
        motion_requested = has_positive_motion_request(text)
        if mock_mode and not read_only and CONDITIONAL_SEQUENCE.search(text):
            try:
                condition = parse_named_condition(text)
            except ValueError:
                return "请确认工位条件和两个分支的动作。本轮没有移动。"
            if condition is not None:
                if not condition.report_only:
                    return self._run_named_condition(condition, cancel)
                read_only = True
        if software_stopped:
            if state_query:
                return self._read_only_reply(True, cancel)
            if not read_only and not CONDITIONAL_SEQUENCE.search(text) and (
                motion_requested or ENGLISH_POSE_SEQUENCE.fullmatch(text.strip())
            ):
                return SOFTWARE_STOP_HINT
        observation = ""
        if getattr(self.provider, "ground_mock_state", False) and mock_mode:
            position = self._read_mock_position(cancel)
            coordinates = [position[axis] for axis in ("x", "y", "z")]
            if state_query:
                return f"当前 XYZ（毫米）为 {coordinates}。"
            pose = next((name for name, target in POSES_MM.items() if list(target) == coordinates), None)
            pose_hint = f"匹配命名工位 {pose}。" if pose else "当前位置不对应已命名工位。"
            start_hint = ""
            contextual_return = CONTEXTUAL_RETURN.search(text)
            if (contextual_return and not PREVIOUS_CONTEXT.search(text)
                    and not NEGATIVE_MOTION_PREFIX.search(text[:contextual_return.start()].rstrip())):
                tool, target = ("move_pose", {"pose": pose}) if pose else ("move_xyz", position)
                start_hint = (
                    f"本轮出发位置是 {coordinates}。用户要求回这个出发位置时，"
                    f"使用工具 {tool}，参数 {json.dumps(target)}。"
                )
            observation = (
                f"本轮开始时、刚读取的模拟机械臂 XYZ（毫米）为 {coordinates}。"
                f"{pose_hint}"
                "旧对话中的坐标只代表之前的状态；若本轮后来移动，使用这次移动的工具回读。"
                f"{start_hint}"
            )
        permission_hint = "本轮只允许读取状态。" if read_only else ""
        if software_stopped:
            permission_hint = "软件停止已锁定，本轮只允许读取状态。"
        prompt = (
            "你是桌面机械臂助理。先分析任务，再串行执行白名单工具。"
            "只有用户明确请求移动时才运动。用工具结果报告成功、故障和模拟状态。"
            "区分用户要求的动作与明确禁止的动作。方向或目标不明确时先询问。"
            "需要当前位置或比较移动前后的读数时，先调用 robot_state。"
            "robot_state 只读取，收到 move_pose 或 move_xyz 成功反馈后才能确认已移动。"
            f"{permission_hint}当前机器人模式 {self.registry.robot.backend.mode}。{observation}\n{self.skills}"
        )
        messages = [{"role": "system", "content": prompt}, *history[-12:],
                    {"role": "user", "content": text.strip()}]
        route = ()
        check_sequence = getattr(self.provider, "check_sequence", None)
        if not (read_only or software_stopped) and check_sequence is not None and motion_requested:
            steps = [part.strip(" ，,。；;！？?!\t\n") for part in SEQUENCE_CONNECTOR.split(text)]
            steps = [step for step in steps if step]
            if len(steps) > 1:
                unclear_step, named_poses = check_sequence(steps, history[-12:], cancel=cancel)
                check_cancel(cancel)
                if unclear_step:
                    return f"第 {unclear_step} 步的要求不清楚，请确认这一步。本轮没有移动。"
                if len(named_poses) > 1 and not CONDITIONAL_SEQUENCE.search(text):
                    route = named_poses
        definitions = [item.function() for item in self.registry.definitions()
                       if not (read_only or software_stopped) or item.name not in MOTION_TOOLS]
        verify_motion = bool(route) or getattr(self.provider, "verify_motion_replies", False)
        check_motion_claim = verify_motion and MOTION_REQUEST.search(text)
        can_repair_motion = check_motion_claim and motion_requested
        moves_completed = 0
        last_position = None
        motion_recheck = False
        recheck_next = False

        def blocked_motion(name, arguments):
            if name not in MOTION_TOOLS:
                return None
            if read_only:
                return self._read_only_reply(state_query, cancel)
            if mock_mode and controller.software_stopped:
                return SOFTWARE_STOP_HINT
            if any(self._matches_pose(name, arguments, pose) for pose in prohibited):
                return "本轮指令禁止前往该工位，未执行这一步。"
            return None

        for _ in range(8):
            check_cancel(cancel)
            repair = getattr(self.provider, "repair_motion", None) if recheck_next else None
            recheck_next = False
            complete = repair if repair is not None else self.provider.complete
            if getattr(self.provider, "cancellable_requests", False):
                response = complete(messages, definitions, cancel=cancel)
            else:
                response = complete(messages, definitions)
            check_cancel(cancel)
            if not isinstance(response, dict):
                raise ProviderError("模型响应格式错误")
            calls = response.get("tool_calls") or []
            content = response.get("content")
            if not calls:
                if route and moves_completed < len(route):
                    return self._incomplete_route(route, moves_completed, last_position)
                if not isinstance(content, str) or not content.strip():
                    raise ProviderError("模型没有给出可用回复")
                if read_only and MOTION_CLAIM.search(content):
                    return self._read_only_reply(state_query, cancel)
                if software_stopped and MOTION_CLAIM.search(content):
                    return SOFTWARE_STOP_HINT
                if check_motion_claim and MOTION_CLAIM.search(content) and not moves_completed:
                    if not can_repair_motion:
                        return "本轮没有执行移动。"
                    if motion_recheck:
                        return "本轮没有执行移动，请确认目标位置后再继续。"
                    motion_recheck = True
                    recheck_next = True
                    messages.extend([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": (
                            "工具记录核对：本轮没有任何运动调用。原请求还在等待执行。"
                            "只有原请求明确要求移动且目标清楚时，请立即调用 move_pose 或 move_xyz。"
                            "请根据实际工具反馈回复。"
                            "如果目标不明确，请说明需要确认的内容。"
                        )},
                    ])
                    continue
                return content.strip()
            validate_tool_calls(calls)
            if repair is not None:
                if len(calls) != 1 or calls[0]["function"]["name"] not in MOTION_TOOLS:
                    return "请确认要去的位置。我还没有执行移动。"
                function = calls[0]["function"]
                arguments = tool_arguments(function)
                blocked_reply = blocked_motion(function["name"], arguments)
                if blocked_reply:
                    return blocked_reply
                result = self.registry.call(function["name"], arguments, cancel=cancel)
                check_cancel(cancel)
                if not result["ok"]:
                    return f"移动未成功：{result['error']['message']}"
                position = result["data"]["xyz_mm"]
                return f"已执行移动。当前 XYZ（毫米）为 {list(position.values())}。"
            assistant = {"role": "assistant", "content": content, "tool_calls": calls}
            messages.append(assistant)
            blocked = False
            for call in calls:
                check_cancel(cancel)
                function = call["function"]
                arguments = tool_arguments(function)
                if blocked:
                    result = {"ok": False, "error": {"code": "skipped", "message": "同批前一步失败，已跳过"}}
                else:
                    blocked_reply = blocked_motion(function["name"], arguments)
                    if blocked_reply:
                        return blocked_reply
                    is_motion = function["name"] in MOTION_TOOLS
                    if route and is_motion:
                        if moves_completed == len(route):
                            return f"已完成确认的 {moves_completed} 次移动，未执行额外动作。"
                        if not self._matches_pose(function["name"], arguments, route[moves_completed]):
                            progress = self._incomplete_route(route, moves_completed, last_position)
                            return f"模型请求的动作与已确认的工位顺序不符。{progress}"
                    result = self.registry.call(function["name"], arguments, cancel=cancel)
                    check_cancel(cancel)
                    if verify_motion and is_motion:
                        if not result["ok"]:
                            reason = result["error"]["message"]
                            detail = f"本轮已完成 {moves_completed} 次移动，后续动作已停止。"
                            if last_position is not None:
                                detail += f"最后确认的 XYZ（毫米）为 {last_position}。"
                            return f"最后一次移动没有成功：{reason}。{detail}"
                        moves_completed += 1
                        xyz = result["data"]["xyz_mm"]
                        last_position = [xyz[axis] for axis in ("x", "y", "z")]
                    blocked = not result["ok"]
                messages.append({
                    "role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False),
                })
        raise ProviderError("已达到工具回合上限")

    def _run_named_condition(self, condition, cancel):
        try:
            position = self._read_mock_position(cancel)
        except ProviderError as error:
            return f"{error}。本轮没有移动。"
        coordinates = tuple(position[axis] for axis in WORKSPACE_MM)
        matches = (coordinates == POSES_MM[condition.pose]) != condition.negated
        summary = "条件满足。" if matches else "条件未满足。"
        route = condition.when_true if matches else condition.when_false
        if not route:
            return f"{summary}保持当前位置。当前 XYZ（毫米）为 {list(coordinates)}。"
        if self.registry.robot.software_stopped:
            return SOFTWARE_STOP_HINT
        for index, pose in enumerate(route):
            result = self.registry.call("move_pose", {"pose": pose}, cancel=cancel, expected_xyz=position)
            check_cancel(cancel)
            if not result["ok"]:
                reason = result["error"]["message"]
                return f"{summary}移动未成功：{reason}。本轮已完成 {index} 次移动，后续动作已停止。"
            position = result["data"]["xyz_mm"]
        coordinates = [position[axis] for axis in WORKSPACE_MM]
        return f"{summary}已完成 {len(route)} 次移动。当前 XYZ（毫米）为 {coordinates}。"

    def _read_mock_position(self, cancel):
        result = self.registry.call("robot_state", {}, source="agent", cancel=cancel)
        check_cancel(cancel)
        if not result["ok"]:
            raise ProviderError(f"无法读取当前模拟状态：{result['error']['message']}")
        return result["data"]["xyz_mm"]

    def _read_only_reply(self, state_query, cancel):
        if state_query and self.registry.robot.backend.mode == "mock":
            position = self._read_mock_position(cancel)
            return f"当前 XYZ（毫米）为 {list(position.values())}。"
        return "本轮没有执行移动。"

    @staticmethod
    def _matches_pose(name, arguments, pose):
        if name == "move_pose":
            return arguments == {"pose": pose}
        return arguments == dict(zip(("x", "y", "z"), POSES_MM[pose]))

    @staticmethod
    def _incomplete_route(route, moves_completed, last_position):
        report = f"路线尚未完成。本轮已完成 {moves_completed}/{len(route)} 次移动。"
        if last_position is not None:
            report += f"最后确认的 XYZ（毫米）为 {last_position}。"
        return report


def tool_arguments(function):
    try:
        return decode(function["arguments"])
    except (ValueError, TypeError, RecursionError):
        return None


def validate_tool_calls(calls):
    if not isinstance(calls, list) or len(calls) > 12:
        raise ProviderError("模型工具批次格式错误或数量超限")
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ProviderError("模型工具调用格式错误")
        call_id, function = call.get("id"), call.get("function")
        if (
            not isinstance(call_id, str) or not call_id or call_id in ids
            or not isinstance(function, dict) or not isinstance(function.get("name"), str)
            or not isinstance(function.get("arguments"), str) or len(function["arguments"]) > 4096
        ):
            raise ProviderError("模型工具调用缺少有效字段")
        ids.add(call_id)
