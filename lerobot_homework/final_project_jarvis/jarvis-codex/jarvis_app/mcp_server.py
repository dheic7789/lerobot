"""以 stdio 公开共享工具。每个 MCP 进程拥有独立 Mock 会话。"""

import json
import sys

from .robot import MockRobot, RobotControl
from .tools import Audit, Registry

VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
LATEST = "2025-11-25"


class RPCError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Server:
    def __init__(self, registry):
        self.registry = registry
        self.negotiated = False
        self.initialized = False

    def dispatch(self, method, params):
        if method == "initialize":
            requested = params.get("protocolVersion")
            if not isinstance(requested, str) or self.negotiated:
                raise RPCError(-32602, "Invalid initialize request")
            self.negotiated = True
            return {"protocolVersion": requested if requested in VERSIONS else LATEST,
                    "serverInfo": {"name": "desk-jarvis", "version": "0.1.0"},
                    "capabilities": {"tools": {}}}
        if method == "ping":
            return {}
        if method == "notifications/initialized":
            self.initialized = self.negotiated
            return None
        if not self.initialized:
            raise RPCError(-32002, "Server not initialized")
        if method == "tools/list":
            return {"tools": [tool.mcp() for tool in self.registry.definitions()]}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in {tool.name for tool in self.registry.definitions()}:
                raise RPCError(-32602, "Unknown tool")
            result = self.registry.call(name, params.get("arguments", {}), source="mcp")
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": not result["ok"]}
        raise RPCError(-32601, "Method not found")

    def handle(self, raw):
        request_id = None
        notification = False
        try:
            request = json.loads(raw)
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                raise RPCError(-32600, "Invalid Request")
            request_id = request.get("id")
            if "id" in request and type(request_id) not in (int, str):
                request_id = None
                raise RPCError(-32600, "Invalid Request ID")
            method = request.get("method")
            if not isinstance(method, str):
                raise RPCError(-32600, "Invalid Request")
            notification = "id" not in request
            params = request.get("params", {})
            if not isinstance(params, dict):
                raise RPCError(-32602, "Invalid params")
            if notification and method != "notifications/initialized":
                return None
            if not notification and method == "notifications/initialized":
                raise RPCError(-32600, "Expected notification")
            result = self.dispatch(method, params)
            if notification:
                return None
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except (ValueError, UnicodeError, RecursionError):
            error = {"code": -32700, "message": "Parse error"}
        except RPCError as failure:
            error = {"code": failure.code, "message": str(failure)}
        except Exception:
            error = {"code": -32603, "message": "Internal error"}
        if notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "error": error}


def serve(log_path):
    server = Server(Registry(RobotControl(MockRobot()), Audit(log_path)))
    for raw in sys.stdin.buffer:
        response = server.handle(raw)
        if response is not None:
            sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            sys.stdout.buffer.flush()
