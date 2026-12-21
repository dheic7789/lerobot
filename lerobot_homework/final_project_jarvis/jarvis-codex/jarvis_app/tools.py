"""LLM、MCP 和手动输入共享的工具白名单及审计。"""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic

from .robot import POSES_MM, WORKSPACE_MM, RobotControl, RobotError, check_cancel


def object_schema(properties):
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict

    def mcp(self):
        return {"name": self.name, "description": self.description, "inputSchema": self.input_schema}

    def function(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.input_schema,
        }}


TOOLS = {
    tool.name: tool for tool in (
        Tool("robot_state", "读取模式、位置和软件停止状态", object_schema({})),
        Tool("move_pose", "模拟机械臂移动到已命名的工位", object_schema({
            "pose": {"type": "string", "enum": list(POSES_MM)},
        })),
        Tool("move_xyz", "模拟机械臂移动到基座坐标中的绝对位置（整数毫米）", object_schema({
            axis: {"type": "integer", "minimum": low, "maximum": high}
            for axis, (low, high) in WORKSPACE_MM.items()
        })),
    )
}


class Audit:
    MAX_LOG_BYTES = 1024 * 1024

    def __init__(self, path: Path | None = None):
        self._lock = Lock()
        self._events = []
        self.path = path
        self._warning_sent = False

    def append(self, **fields):
        event = {"time_utc": datetime.now(timezone.utc).isoformat(), **fields}
        with self._lock:
            self._events.append(event)
            del self._events[:-250]
            if self.path is not None:
                try:
                    self._persist(event)
                except OSError:
                    if not self._warning_sent:
                        print("无法写入工具日志，本次会话继续保留内存记录。", file=sys.stderr)
                        self._warning_sent = True

    def _persist(self, event):
        record = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size + len(record) > self.MAX_LOG_BYTES:
            self.path.replace(self.path.with_suffix(".1.jsonl"))
        with self.path.open("ab") as stream:
            stream.write(record)

    def snapshot(self):
        with self._lock:
            return list(self._events)


class Registry:
    def __init__(self, robot: RobotControl, audit: Audit):
        self.robot = robot
        self.audit = audit

    def definitions(self):
        return (
            list(TOOLS.values()) if self.robot.backend.mode == "mock"
            else [TOOLS["robot_state"]]
        )

    def call(self, name, arguments, source="agent", *, cancel=None, expected_xyz=None):
        start = monotonic()
        tool = TOOLS.get(name) if isinstance(name, str) else None
        label = tool.name if tool else "unknown"
        try:
            if cancel is not None:
                check_cancel(cancel)
            if tool is None:
                raise RobotError("unknown_tool", "未知工具")
            if tool not in self.definitions():
                raise RobotError("real_disabled", "实机模式仅开放状态工具")
            self._validate(tool, arguments)
            if tool.name == "robot_state":
                data = self.robot.state()
            else:
                target = (POSES_MM[arguments["pose"]] if tool.name == "move_pose"
                          else tuple(arguments[axis] for axis in WORKSPACE_MM))
                data = self.robot.move(target, cancel=cancel, expected_xyz=expected_xyz)
            result = {"ok": True, "data": data}
        except RobotError as error:
            result = {"ok": False, "error": {"code": error.code, "message": str(error)}}
        except Exception:
            result = {"ok": False, "error": {"code": "tool_failure", "message": "工具执行失败"}}
        self.audit.append(
            event="tool_call", tool=label, mode=self.robot.backend.mode, source=source,
            ok=result["ok"], code=result.get("error", {}).get("code"),
            elapsed_ms=round((monotonic() - start) * 1000),
        )
        return result

    @staticmethod
    def _validate(tool, arguments):
        fields = tool.input_schema["properties"]
        if not isinstance(arguments, dict) or arguments.keys() != fields.keys():
            raise RobotError("invalid_arguments", "缺少参数或存在多余参数")
        for name, prop in fields.items():
            value = arguments[name]
            if prop["type"] == "integer":
                if type(value) is not int:
                    raise RobotError("invalid_arguments", f"{name} 必须是整数")
                if not prop["minimum"] <= value <= prop["maximum"]:
                    raise RobotError("workspace", f"{name} 超出模拟工作空间")
            elif not isinstance(value, str) or value not in prop["enum"]:
                raise RobotError("invalid_arguments", f"{name} 不在允许值中")
