"""Isolated supervised stage terminal. No API key, model, speech or automatic port selection."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

from ..arm_route import SAFETY_NOTICE, confirm_terminal, fresh, journal
from ..arm_trials import verify_trial
from ..commission import JogPlan, checked_snapshot, execute_jog, open_bus
from ..preflight import capture, load_ranges, save_report
from ..robot import RealRobot, RobotError, check_cancel
from ..strict_json import read_config
from . import approval, sheet
from .recipe import Segment, checklist, compile_plan, preview, unit
from .supervised import execute_segment
from .teaching import MARGIN, parse_book


def _require(phrase, cancel):
    if confirm_terminal(phrase, cancel) is not True:
        raise RobotError("operator_declined", "未得到本次现场确认。已停止后续步骤。")
    check_cancel(cancel)


def _observe(port, ranges, digest, log):
    snapshot = capture(RealRobot(port), ranges, digest)
    journal(log, status="independent_read", report=snapshot)
    checked_snapshot(snapshot, ranges, digest)
    return snapshot


def _probe(plan, report, log, directory, cancel):
    """One supported, unloaded J6 step only. Not exposed to natural language."""
    record = {
        **plan.preview(),
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "torque_release_confirmed": None,
        "status": "failed",
    }
    journal(log, status="jaw_pending", trial=record)
    try:
        print("先清空夹爪与夹点，确认有人持续支撑。仅允许空载一步。")
        _require(plan.confirmation, cancel)
        fresh(report)
        with open_bus(plan.port) as bus:
            record.update(execute_jog(bus, plan, cancel, receipt=record))
        record["status"] = "completed"
        verify_trial(record, plan, combined=True)
        second = _observe(plan.port, plan.ranges, plan.ranges_sha256, log)
        port, position, limits = checked_snapshot(second, plan.ranges, plan.ranges_sha256)
        if position != plan.after or port != plan.port or limits != plan.internal_limits:
            raise ValueError("夹爪独立复检与目标不符。")
        print("请确认空载一步方向正确、扭矩已释放，夹爪和其他关节没有异常。")
        _require("CHECK J6", cancel)
        record["operator_verified"] = True
        save_report(directory / "jaw.json", record)
    except BaseException:
        record["status"] = "failed"
        raise
    finally:
        journal(log, status="jaw_review", trial=record)


def _operate(book, segments, report, log, directory, ranges, trial_name, cancel):
    print(SAFETY_NOTICE)
    print(
        "仅用已验收的同一装配和轻微软质物品。请核对空盒、支撑、夹点、琴键、工具、所有途经位置及断电装置。"
    )
    _require(f"READY {book.port} {book.identity[:8]}", cancel)
    for i, segment in enumerate(segments, 1):
        check_cancel(cancel)
        book.live_match(report)
        print(f"第 {i} 段，{segment.label}。请再次核对当前实际位置、场景与支撑。")
        # The separate motion prompt is evaluated only after all approvals.
        result = execute_segment(book, segment, report, cancel, log, confirm=confirm_terminal)
        print("已回到停靠位并回读释放。仍请保持支撑，正在独立复查。")
        report = _observe(book.port, ranges, book.digest, log)
        book.live_match(report)
        if segment.bpm:
            print("请核对按键、实际琴声和回撤。读数不能证明发声。")
            observed = "SOUNDED"
        else:
            print("请确认物品已经放进指定空盒且夹爪已空，后续路径清空。")
            observed = "PLACED"
        _require(f"{observed} {i}", cancel)
        journal(log, status="operator_observed", index=i, observation=observed)
        if trial_name:
            receipt = approval.acceptance(book, segment.units[0], result)
            approval.verified(book, receipt)
            save_report(directory / (trial_name + ".json"), receipt)
    journal(log, status="completed", segments=len(segments))


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--sheet", type=Path, help="从桌面导出的无授权任务单")
    task.add_argument("--test-unit", help="独立验收单个示教周期，例如 key1")
    task.add_argument("--jaw-step", type=int, choices=(-1, 1), help="独立空载夹爪一步")
    parser.add_argument("--ranges-file", type=Path)
    parser.add_argument("--book", type=Path)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--arm-trials", type=Path)
    parser.add_argument("--jaw-trial", type=Path)
    parser.add_argument("--proof", type=Path, action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只检查文件，默认")
    mode.add_argument("--confirm", action="store_true", help="进入现场人工逐段确认")
    parser.add_argument("--port")
    parser.add_argument("--new-log-dir", type=Path)
    return parser.parse_args(argv)


def run(args):
    if args.confirm:
        if not (
            args.port
            and args.preflight_report
            and args.new_log_dir
            and args.arm_trials
            and sys.stdin.isatty()
        ):
            raise ValueError("需要本地交互终端、明确串口、只读报告、验收文件和全新日志目录。")
    elif args.port or args.new_log_dir:
        raise ValueError("离线检查不接受串口或执行日志目录。")
    if (
        not args.confirm
        and args.sheet
        and not (
            args.book
            or args.preflight_report
            or args.arm_trials
            or args.jaw_trial
            or args.proof
            or args.ranges_file
        )
    ):
        program = sheet.load(args.sheet)
        print(program.describe())
        print(checklist(program))
        print("仅列出准备事项，未加载示教，未打开串口。")
        return
    if not args.ranges_file:
        raise ValueError("核对现场配置需要已验证的关节范围文件。")
    ranges, digest = load_ranges(args.ranges_file)
    report = read_config(args.preflight_report)[0] if args.preflight_report else None
    if report is not None:
        port, start, limits = checked_snapshot(report, ranges, digest)
        if args.confirm and (args.port.upper() != port):
            raise ValueError("指定串口与体检不一致。")
    if args.jaw_step is not None:
        if args.book or not report or args.proof or args.jaw_trial:
            raise ValueError("空载一步只接受体检、范围和臂体验收记录。")
        target = start[-1] + args.jaw_step
        lo, hi = ranges[6]
        if not lo + MARGIN <= target <= hi - MARGIN:
            raise ValueError("夹爪目标余量不足。")
        jaw = JogPlan(port, 6, start, limits, target, ranges, digest)
        print("夹爪单独空载一步", jaw.confirmation)
    else:
        if not args.book:
            raise ValueError("需要本机任务示教表。")
        book = parse_book(read_config(args.book)[0], ranges, digest)
        if report is not None:
            book.live_match(report)
        if args.sheet:
            program = sheet.load(args.sheet)
            print("请核对当次现场初始摆放。" + program.start.describe() + "左右盒均须为空。")
            print(program.describe())
            print(checklist(program, book))
            segments = compile_plan(book, program)
        else:
            single = unit(book, args.test_unit)
            segments = (Segment(single.name, (single,), 96 if single.piano else 0),)
        print(preview(segments))
        print("先回停靠位再按下一个键，现场时长受回读和机械移动限制。")
        missing = approval.missing(book, segments, (read_config(p)[0] for p in args.proof))
        if missing and not args.test_unit:
            print("还需逐项验收 " + "、".join(missing))
            if args.confirm:
                raise ValueError("缺少相应按键或取放记录，不能执行任务单。")
    if args.arm_trials or args.jaw_trial or args.confirm:
        if not args.arm_trials or not report:
            raise ValueError("核对关节验收记录需要体检和 J1–J5 记录。")
        if args.confirm and args.jaw_step is None and not args.jaw_trial:
            raise ValueError("现场示教任务需要单独的 J6 空载验收记录。")
        approval.joint_trials(
            read_config(args.arm_trials)[0],
            read_config(args.jaw_trial)[0] if args.jaw_trial else None,
            port,
            start,
            limits,
            ranges,
            digest,
        )
    if not args.confirm:
        print("以上仅为离线核对，未访问串口。")
        return
    fresh(report)
    cancel = Event()
    directory = args.new_log_dir
    directory.mkdir(exist_ok=False)
    with (directory / "results.jsonl").open("x", encoding="utf-8") as log:
        journal(log, status="checked", report=report, ranges_sha256=digest)
        print(SAFETY_NOTICE)
        try:
            if args.jaw_step is not None:
                _probe(jaw, report, log, directory, cancel)
            else:
                journal(
                    log,
                    status="planned",
                    teaching_sha256=book.identity,
                    segments=[s.identity for s in segments],
                    task=sheet.document(program) if args.sheet else None,
                )
                _operate(book, segments, report, log, directory, ranges, args.test_unit, cancel)
        except BaseException as error:
            journal(log, status="stopped", code=getattr(error, "code", type(error).__name__))
            raise


def main(argv=None):
    args = _arguments(argv)
    try:
        run(args)
        return 0
    except (RobotError, ValueError) as error:
        print(str(error), file=sys.stderr)
    except (OSError, ImportError, EOFError):
        print("文件、交互或驱动不可用。请核对现场状态、扭矩释放和记录。", file=sys.stderr)
    except KeyboardInterrupt:
        print("已中止。请持续支撑，释放不明时立即使用独立断电装置。", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
