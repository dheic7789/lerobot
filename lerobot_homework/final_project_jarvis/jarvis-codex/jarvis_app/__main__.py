import argparse
import os
from pathlib import Path
import sys

from . import __version__
from .agent import PROJECT, Agent, MockProvider, ProviderError, provider_for, settings
from .hearing import load_hearing
from .robot import MockRobot, RealRobot, RobotControl
from .tools import Audit, Registry


def main():
    parser = argparse.ArgumentParser(description="Desk JARVIS")
    parser.add_argument("--version", action="version", version=f"Desk JARVIS {__version__}")
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--text", metavar="REQUEST", help="执行一轮文字请求")
    entry.add_argument("--mcp", action="store_true", help="启动 MCP stdio 服务")
    entry.add_argument("--preflight", action="store_true", help="生成 Mock 或指定 COM 的只读体检 JSON")
    parser.add_argument("--dry-run", action="store_true", help="强制使用 Mock 模型和 Mock 机械臂")
    parser.add_argument("--local-ai", action="store_true", help="本地 Qwen 模型，机械臂为 Mock")
    parser.add_argument("--assets-dir", type=Path, help="为本地 Qwen 指定现有模型资产目录")
    parser.add_argument("--real-read-port", help="显式指定 COM，供桌面或 --preflight 只读检查")
    parser.add_argument("--ranges-file", type=Path, help="在实机体检中对照已确认的软件关节范围")
    parser.add_argument("--report", type=Path, help="保存体检 JSON 到一个新文件")
    args = parser.parse_args()
    has_real_port = args.real_read_port is not None
    if args.local_ai and (args.dry_run or has_real_port or args.mcp or args.preflight):
        parser.error("--local-ai 只用于 Mock 桌面或 --text 请求")
    if args.assets_dir is not None and not args.local_ai:
        parser.error("--assets-dir 需要 --local-ai")
    if has_real_port and (args.text is not None or args.mcp or args.dry_run):
        parser.error("--real-read-port 只能用于桌面或只读体检，不能与 --text、--mcp 或 --dry-run 同用")
    if args.report is not None and not args.preflight:
        parser.error("--report 需要 --preflight")
    if args.ranges_file is not None and (not args.preflight or not has_real_port):
        parser.error("--ranges-file 需要 --preflight 和显式 --real-read-port")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    log_path = Path(PROJECT) / "runtime" / f"tools-{os.getpid()}.jsonl"
    if args.mcp:
        from .mcp_server import serve

        serve(log_path)
        return 0
    local_provider = None
    try:
        if args.preflight:
            from .preflight import run

            return run(args.real_read_port, args.ranges_file, args.report)
        config = settings()
        if args.local_ai:
            from .local_model import LocalProvider

            local_provider = LocalProvider() if args.assets_dir is None else LocalProvider(args.assets_dir)
            provider = local_provider
        else:
            provider = MockProvider() if args.dry_run else provider_for(config)
        audit = Audit(log_path)
        mock = RobotControl(MockRobot())
        if args.text is not None:
            result = Agent(provider, Registry(mock, audit)).run(args.text)
            print(f"[robot=mock model={provider.name}] {result}")
            return 0

        import tkinter as tk

        from .ui import Desk

        modes = {"mock": mock}
        if has_real_port:
            real = RealRobot(args.real_read_port)
            modes[real.mode] = RobotControl(real)
        root = tk.Tk()
        Desk(root, provider, modes, audit, load_hearing(config))
        root.mainloop()
        return 0
    except (ProviderError, ValueError) as error:
        if args.local_ai and args.text is None:
            from tkinter import messagebox

            messagebox.showerror("Desk JARVIS 本地模型", str(error))
        else:
            print(error, file=sys.stderr)
        return 2
    finally:
        if local_provider is not None:
            local_provider.close()


if __name__ == "__main__":
    raise SystemExit(main())
