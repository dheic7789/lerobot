"""Launch the JARVIS simulation or inspect a single spoken plan without any devices."""

import argparse
import json
import sys
from pathlib import Path
from threading import Event

from ..agent import MockProvider, ProviderError, RemoteProvider
from ..hearing import load_hearing
from . import sheet
from .director import Director
from .model import Board
from .sound import export


def main(argv=None):
    parser = argparse.ArgumentParser(description="JARVIS 桌面与钢琴，始终为模拟模式。", allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", help="默认只预演")
    parser.add_argument("--text", help="在命令行离线检查一条指令")
    parser.add_argument("--pads", nargs=3, help="三个模拟取物位，例如 红球 绿方块 空")
    parser.add_argument("--seed", type=int, help="复现本地旋律")
    parser.add_argument("--wav", type=Path, help="导出合成旋律，不覆盖已有文件")
    parser.add_argument("--sheet", type=Path, help="导出不含舵机位置的任务单，不覆盖已有文件")
    parser.add_argument("--deepseek", action="store_true", help="允许向 DeepSeek 发送简短的节目编排请求")
    args = parser.parse_args(argv)
    if args.text is None and (args.pads or args.wav or args.sheet):
        parser.error("指定 --pads、--sheet 或 --wav 时需提供 --text")
    try:
        provider = RemoteProvider("deepseek", "deepseek-flash") if args.deepseek else MockProvider()
        if args.text is None:
            import tkinter as tk

            from .window import Studio

            root = tk.Tk()
            Studio(root, provider, load_hearing({}), seed=args.seed)
            root.mainloop()
            return 0
        board = Board.from_labels(*args.pads) if args.pads else None
        d = Director(provider=provider, seed=args.seed, board=board)
        answer = d.ask(args.text)
        report = {"mode": "simulation", "message": answer.message, "before": d.board.describe()}
        if d.pending:
            outcome = d.run(d.pending, Event(), lambda _: None)
            report.update(status=outcome.status, after=outcome.board.describe(), keys=outcome.keys)
        else:
            report["status"] = "preview" if answer.plan else "no_action"
        if args.wav:
            if not (answer.plan and answer.plan.score):
                raise ValueError("当前没有可导出的曲谱。")
            export(args.wav, answer.plan.score)
        if args.sheet:
            sheet.save(args.sheet, answer.plan)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, ProviderError) as error:
        print(str(error), file=sys.stderr)
    except OSError:
        print("无法保存文件，请选择可写的新路径。", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
