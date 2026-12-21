"""Session-owned localhost Qwen runtime for the simulation-only launcher."""

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
from threading import Event, Lock, Thread
from time import monotonic
import urllib.error
import urllib.request

from .agent import CLARIFY_MOTION, CONTEXTUAL_RETURN, MOTION_TOOLS, NoRedirect, PROJECT, ProviderError, request_chat
from .robot import POSES_MM, check_cancel
from .tools import object_schema


class LocalProvider:
    name = "qwen-local"
    alias = "jarvis-qwen"
    verify_motion_replies = True
    ground_mock_state = True
    cancellable_requests = True
    supports_piano_demo = True

    def __init__(self, assets=None):
        directory = Path(assets) if assets is not None else PROJECT / "models" / "local-ai"
        self.binary = directory / "llama" / "llama-server.exe"
        self.model = directory / "qwen3-4b-instruct-q4.gguf"
        if not self.binary.is_file() or not self.model.is_file():
            raise ProviderError("本地 Qwen 模型或推理程序尚未安装，请检查 models/local-ai")
        self._key = secrets.token_urlsafe(24)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self._closed = Event()
        self._lock = Lock()
        self._process = None
        self._url = None
        self._ready = False
        self._load_status = ("等待加载", None)

    @property
    def load_status(self):
        return self._load_status

    def prewarm(self):
        try:
            self._ensure_ready()
        except ProviderError:
            # An explicit request can retry and show the error to the user.
            pass

    def complete(self, messages, tools, *, cancel=None):
        return self._request(messages, tools, cancel=cancel)

    def check_sequence(self, steps, history, *, cancel=None) -> tuple[int, tuple[str, ...]]:
        """Return the first unclear step and the fixed sequence of named poses, if any."""
        targets = [*POSES_MM, "none", "flexible"]
        schema = object_schema({
            "steps": {
                "type": "array", "minItems": len(steps), "maxItems": len(steps),
                "items": object_schema({
                    "meaning": {"type": "string"}, "clear": {"type": "boolean"},
                    "target": {"type": "string", "enum": targets},
                }),
            },
        })
        context = [message for message in history if message.get("role") in {"user", "assistant"}]
        review_messages = [
            {"role": "system", "content": (
                "检查模拟机械臂指令的转写，输出 steps，顺序和数量与输入的 steps 相同。"
                "每步先用几个字写 meaning，再填写 clear 表示含义是否确定。"
                "显式方向优先：‘朝右冻一下’的 meaning 是向右动，clear 为 true。"
                "‘到左手边’的 target 是 left，‘回出发的地方’的 target 是 flexible，均为 true。"
                "读位置、停住、条件说明等无需移动的要求也可以明确。"
                "target 填这一项明确要求且无条件执行的工位，左侧 left、右侧 right、原位 home、准备位 ready。"
                "没有要求移动的项填 none。移动有条件、引用本轮起点、指定坐标或含多个目的地时填 flexible。"
                "不能擅自指定工位或坐标。若某步没有可辨认的指令或必须假设目标，"
                "将 meaning 写为不明，clear 写为 false。只为明确引用的内容使用 context。"
            )},
            {"role": "user", "content": json.dumps({
                "context": context, "steps": dict(enumerate(steps, start=1)),
            }, ensure_ascii=False)},
        ]
        reply = self._request(
            review_messages, [], response_format={"type": "json_schema", "schema": schema}, cancel=cancel,
        )
        try:
            checks = json.loads(reply["content"])["steps"]
            if not isinstance(checks, list) or len(checks) != len(steps):
                raise ValueError
            flags = [check["clear"] for check in checks]
            planned = [check["target"] for check in checks]
            if any(type(flag) is not bool for flag in flags) or any(target not in targets for target in planned):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise ProviderError("无法确认多步指令，请重新描述。本轮没有移动。") from None
        unclear = next((step for step, clear in enumerate(flags, start=1) if not clear), 0)
        if unclear or "flexible" in planned or any(CONTEXTUAL_RETURN.search(step) for step in steps):
            return unclear, ()
        route = tuple(target for target in planned if target != "none")
        return unclear, route

    def repair_motion(self, messages, tools, *, cancel=None):
        allowed = {tool["function"]["name"] for tool in tools} & MOTION_TOOLS
        schema = object_schema({
            "action": {"type": "string", "enum": sorted(allowed | {CLARIFY_MOTION})},
            "pose": {"type": "string", "enum": list(POSES_MM)},
            **{axis: {"type": "integer"} for axis in ("x", "y", "z")},
        })
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in messages[1:-2] if message.get("content")
        ]
        planner_messages = [
            {"role": "system", "content": (
                "你只为模拟机械臂选择一个动作。最后一条用户消息是本轮请求；"
                "如果用户引用此前的起点，使用先前对话中明确报告的起点。"
                "工位原位 home=[165,0,120]；其余工位可选 left、right、ready。"
                "选择命名工位时 action=move_pose，x,y,z 填 0；"
                "选择确切坐标时 action=move_xyz，填写 x,y,z；"
                "目标不清楚或没有明确移动请求时 action=clarify_motion。"
            )},
            {"role": "user", "content": json.dumps(history, ensure_ascii=False)},
        ]
        answer = self._request(
            planner_messages, [], response_format={"type": "json_schema", "schema": schema}, cancel=cancel,
        )
        try:
            plan = json.loads(answer["content"])
            name = plan["action"]
            if name == "move_pose" and name in allowed:
                arguments = {"pose": plan["pose"]}
            elif name == "move_xyz" and name in allowed:
                arguments = {axis: plan[axis] for axis in ("x", "y", "z")}
            else:
                name, arguments = CLARIFY_MOTION, {}
        except (TypeError, ValueError, KeyError):
            name, arguments = CLARIFY_MOTION, {}
        return {"tool_calls": [{
            "id": "checked-local-motion", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}

    def _request(self, messages, tools, response_format=None, cancel=None):
        base_url = self._ensure_ready(cancel)
        payload = {
            "model": self.alias,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 256,
        }
        if response_format is None:
            payload.update(tools=tools, tool_choice="auto")
        else:
            payload["response_format"] = response_format
        if cancel is None:
            return request_chat(self._opener, f"{base_url}/v1/chat/completions", payload, self._key, timeout=75)
        check_cancel(cancel)
        with self._lock:
            process = self._process
        done = Event()

        def interrupt_if_cancelled():
            while not done.wait(0.05):
                if cancel.is_set():
                    if process is not None:
                        self._release(process)
                    return

        monitor = Thread(target=interrupt_if_cancelled, daemon=True)
        monitor.start()
        try:
            return request_chat(self._opener, f"{base_url}/v1/chat/completions", payload, self._key, timeout=75)
        finally:
            done.set()
            monitor.join()
            check_cancel(cancel)

    def _ensure_ready(self, cancel=None):
        cancel = cancel if cancel is not None else Event()
        with self._lock:
            check_cancel(cancel)
            if self._closed.is_set():
                raise ProviderError("本地模型会话已关闭")
            if self._process is None or self._process.poll() is not None:
                self._ready = False
                self._load_status = ("正在加载", None)
                try:
                    self._process, self._url = self._start_process()
                except ProviderError as error:
                    self._load_status = ("加载失败", str(error))
                    raise
            process, url = self._process, self._url
            if self._ready:
                return url
        try:
            self._wait_ready(url, process, cancel)
        except ProviderError as error:
            self._release(process, load_error=str(error))
            raise
        with self._lock:
            check_cancel(cancel)
            if self._process is not process or self._closed.is_set():
                raise ProviderError("本地模型会话已关闭")
            self._ready = True
            self._load_status = ("就绪", None)
            return url

    def _start_process(self):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
        except OSError:
            raise ProviderError("无法为本地模型打开回环端口，请检查本机权限") from None
        url = f"http://127.0.0.1:{port}"
        env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "TEMP", "TMP")
               if name in os.environ}
        system_root = Path(env.get("SystemRoot", r"C:\Windows"))
        env["PATH"] = os.pathsep.join((str(system_root / "System32"), str(system_root)))
        env["LLAMA_API_KEY"] = self._key
        arguments = [
            str(self.binary.resolve()), "--model", str(self.model.resolve()),
            "--host", "127.0.0.1", "--port", str(port), "--alias", self.alias,
            "--jinja", "--ctx-size", "8192", "--threads", "8", "--n-gpu-layers", "0",
            "--parallel", "1", "--no-agent", "--no-webui", "--no-ui-mcp-proxy",
            "--no-slots", "--cache-prompt",
        ]
        try:
            process = subprocess.Popen(
                arguments, cwd=self.binary.parent.resolve(), env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            raise ProviderError("无法启动本地 Qwen 推理程序") from None
        return process, url

    def _wait_ready(self, url, process, cancel):
        request = urllib.request.Request(
            f"{url}/v1/models", headers={"Authorization": f"Bearer {self._key}"},
        )
        deadline = monotonic() + 60
        while monotonic() < deadline and not self._closed.is_set():
            check_cancel(cancel)
            if process.poll() is not None:
                raise ProviderError("本地模型加载失败，请检查模型文件和可用内存")
            try:
                with self._opener.open(request, timeout=0.8) as reply:
                    data = json.loads(reply.read(32768))
                if any(item.get("id") == self.alias for item in data.get("data", [])):
                    return
            except (OSError, ValueError, AttributeError, TypeError):
                pass
            self._closed.wait(0.2)
        raise ProviderError("本地模型加载超时或会话已关闭")

    @staticmethod
    def _stop_process(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)

    def _release(self, expected=None, *, load_error=None):
        with self._lock:
            process = self._process
            if expected is not None and process is not expected:
                return
            self._process, self._url, self._ready = None, None, False
            self._load_status = ("加载失败", load_error) if load_error is not None else ("等待加载", None)
        if process is not None:
            self._stop_process(process)

    def close(self):
        self._closed.set()
        self._release()
