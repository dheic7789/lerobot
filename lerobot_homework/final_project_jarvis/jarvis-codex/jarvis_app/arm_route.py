"""Operator-supervised named poses. No serial access during planning."""
import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from threading import Event

from .agent import MockProvider, ProviderError, RemoteProvider
from .commission import (MAX_DELTA, checked_snapshot, execute_jog, load_preflight_report,
                         make_plan, open_bus)
from .motion_plan import POSE_LABELS, Profile, parse_profile, plan_route, sample_profile
from .preflight import JOINT_IDS, load_ranges
from .arm_trials import checked_trials, trial_index
from .record_poses import binding
from .robot import RobotError, check_cancel
from .arm_language import interpret
from .arm_types import Context


def fresh(report):
    try:
        stamp = datetime.fromisoformat(report["time_utc"])
        age = (datetime.now(timezone.utc) - stamp).total_seconds()
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("体检时间无效。") from exc
    if not 0 <= age <= 300:
        raise ValueError("请重新生成五分钟内的只读体检。")


def compile_steps(profile, route, report, ranges, digest, trial=None):
    port, before, limits = checked_snapshot(report, ranges, digest)
    approved = checked_trials(trial, port, before, limits, ranges, digest)
    if not profile or profile.synthetic or profile.limits != tuple(ranges[j] for j in JOINT_IDS):
        raise ValueError("需要与体检软件范围完全一致的 recorded 工位。")
    if before not in profile.poses.values():
        raise ValueError("当前六轴位置不匹配任何实测工位。")
    preview = plan_route(profile, before, route)
    steps = []
    for name, target in preview.waypoints:
        changed = [j for j in JOINT_IDS if before[j-1] != target[j-1]]
        if len(changed) != 1 or changed[0] == 6:
            raise ValueError("每段必须恰好改变 J1–J5 中一个关节，不允许原地或夹爪动作。")
        joint = changed[0]
        delta = target[joint-1] - before[joint-1]
        if abs(delta) > min(profile.max_step, MAX_DELTA):
            raise ValueError("工位间距超出点动上限，不能自动拆分。")
        if not steps:
            plan = make_plan(report, ranges, digest, joint, delta)
        else:
            plan = replace(steps[0][1], before=before, joint=joint, target=target[joint-1])
        if joint not in approved and (len(route)!=1 or abs(delta)!=1):
            raise ValueError(f"J{joint} 尚未验收，仅允许单独提出一步请求。")
        steps.append((name, plan))
        before = target
    return steps


@dataclass(frozen=True)
class Inspection:
    """A checked read-only snapshot. It has no authority to open a serial port."""
    port: str
    position: tuple[int, ...]
    report: dict
    ranges: dict
    digest: str
    trial: dict | None
    profile: Profile | None

    @classmethod
    def check(cls, report, ranges, digest, trial=None, raw_profile=None):
        port, position, limits = checked_snapshot(report, ranges, digest)
        profile = None
        if raw_profile is not None:
            profile = parse_profile(raw_profile)
            if profile.synthetic or raw_profile.get("workcell") != binding(port, limits, digest):
                raise ValueError("工位与本次体检不匹配，请使用 record_poses 重新生成。")
            if profile.limits != tuple(ranges[j] for j in JOINT_IDS):
                raise ValueError("工位文件的软件范围与本次体检不一致。")
            if len(set(profile.poses.values())) != len(profile.poses):
                raise ValueError("工位表存在重复位置，无法区分工位。")
        checked_trials(trial, port, position, limits, ranges, digest)
        return cls(port, position, report, ranges, digest, trial, profile)

    def context(self):
        return Context(self.position,self.profile,accepted=frozenset(trial_index(self.trial)))

    def compile(self, intent):
        if intent.kind not in ("motion", "preview"):
            raise ValueError("没有可核对的动作。")
        if intent.jog:
            jog = intent.jog
            plan = make_plan(self.report, self.ranges, self.digest, jog.joint, jog.delta)
            approved = checked_trials(self.trial, self.port, self.position, plan.internal_limits,
                                      self.ranges, self.digest)
            if jog.joint not in approved and abs(jog.delta)!=1:
                raise ValueError(f"J{jog.joint} 尚未验收，只允许明确的一步指令。")
            return (("jog", plan),)
        return tuple(compile_steps(self.profile, intent.route, self.report, self.ranges, self.digest, self.trial))


def simulate_jog(position, limits, jog):
    index = jog.joint - 1
    target = position[index] + jog.delta
    if not limits[index][0] <= target <= limits[index][1]:
        raise ValueError("点动目标超出软件范围。")
    return position[:index] + (target,) + position[index+1:]


def journal(output, **data):
    output.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), **data},
                            ensure_ascii=False, allow_nan=False) + "\n")
    output.flush()
    os.fsync(output.fileno())


def confirm_terminal(phrase, cancel):
    if not sys.stdin.isatty():
        return False
    check_cancel(cancel)
    return input(f"逐项核对，输入 {phrase} 执行，其他输入退出\n> ").strip() == phrase


SAFETY_NOTICE = "确认装配与工位一致、全程有支撑、独立供电、可立即断电，手离开夹点且运动区已清空。"


def failure_notice(record):
    """Describe only observed outcomes. A planned target is not a write receipt."""
    phase = record.get("phase")
    if phase is None:
        return f"第 {record['index']} 段在写入前中止。"
    label = {"hold":"保持当前位置", "enable":"使能", "move":"点动",
             "postcheck":"释放后复查"}.get(phase,"执行")
    joint = record["joint"]
    message = f"第 {record['index']} 段 J{joint} 在{label}阶段中止。"
    if phase in ("hold","enable"):
        message += f"未发送 {record['target_steps']} 步的点动目标。"
    if record.get("torque_release_confirmed") is True:
        return message + f"已回读 J{joint} 扭矩关闭。请保持支撑，重新只读检查。"
    return message + f"J{joint} 扭矩释放未确认，请保持支撑并立即独立断电。"


def supervise(steps, report, output, cancel, *, confirm=confirm_terminal, notify=print):
    notify(SAFETY_NOTICE)
    receipts = []
    for index, (name, plan) in enumerate(steps, 1):
        record = {**plan.preview(), "index": index, "pose": name, "torque_release_confirmed": None}
        journal(output, status="pending", **record)
        try:
            check_cancel(cancel)
            fresh(report)
            phrase = f"{index} {name} {plan.confirmation}"
            if confirm(phrase, cancel) is not True:
                raise RobotError("declined", "本段未确认，已退出。")
            fresh(report)
            check_cancel(cancel)
            with open_bus(plan.port) as bus:
                record.update(execute_jog(bus, plan, cancel, receipt=record))
            if record["position_after_release_steps"] != plan.target or record["position_before_release_steps"] != plan.target:
                raise RobotError("route_drift", "未精确到位或释放后发生偏移，停止后续动作。")
        except BaseException as error:
            notice = failure_notice(record)
            try:
                journal(output, status="failed", code=getattr(error, "code", type(error).__name__),
                        notice=notice, **record)
            except OSError:
                notify("未能写入故障日志，请立即核对扭矩释放状态。")
            notify(notice)
            raise
        journal(output, status="completed", **record)
        receipts.append(record)
        notify(f"第 {index} 段到位，已回读扭矩释放。")
    return tuple(receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--text", required=True)
    parser.add_argument("--deepseek", action="store_true", help="明确允许云端解析口语")
    for flag in ("profile", "ranges-file", "preflight-report", "trial", "result"):
        parser.add_argument("--"+flag, type=Path)
    parser.add_argument("--port")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--confirm", action="store_true", help="进入逐段人工确认，默认仅预演")
    args = parser.parse_args(argv)
    try:
        if args.confirm and not (args.port and args.result and args.preflight_report
                                 and args.ranges_file and sys.stdin.isatty()):
            raise ValueError("执行需要交互终端、明确端口、体检、范围及新日志路径。")
        if not args.confirm and (args.port or args.result):
            raise ValueError("预演不接受串口或执行日志参数。")
        raw_profile = load_preflight_report(args.profile) if args.profile else None
        inspection = None
        if args.preflight_report or args.ranges_file or args.trial:
            if not (args.preflight_report and args.ranges_file):
                raise ValueError("真机核对需要同时提供体检和范围。")
            ranges, digest = load_ranges(args.ranges_file)
            report = load_preflight_report(args.preflight_report)
            trial = load_preflight_report(args.trial) if args.trial else None
            inspection = Inspection.check(report, ranges, digest, trial, raw_profile)
            position, profile = inspection.position, inspection.profile
            if args.confirm and args.port.upper() != inspection.port:
                raise ValueError("指定端口与体检不一致。")
            if args.confirm:
                fresh(report)
        else:
            profile = parse_profile(raw_profile) if args.profile else sample_profile()
            position = profile.poses[profile.origin]
        cancel = Event()
        provider = RemoteProvider("deepseek", "deepseek-flash") if args.deepseek else MockProvider()
        context = inspection.context() if inspection else Context(position,profile)
        intent = interpret(provider,args.text,context,cancel)
        print(intent.reason)
        if intent.kind not in ("motion","preview"):
            return 0
        if intent.kind == "preview" and args.confirm:
            raise ValueError("预览指令无法执行。")
        if inspection is None:
            if intent.jog:
                target = simulate_jog(position, profile.limits, intent.jog)
                print("仅模拟", intent.jog.describe(), "从", position, "到", target)
            else:
                print(plan_route(profile, position, intent.route).describe())
            return 0
        steps = inspection.compile(intent)
        print("真机候选路线，尚未执行" if args.confirm else "仅离线核对，未打开串口")
        for name, plan in steps:
            print(POSE_LABELS.get(name, "相对点动"), plan.confirmation, "起点", plan.before)
        if args.confirm:
            with args.result.open("x", encoding="utf-8") as output:
                supervise(steps, report, output, cancel)
        return 0
    except (RobotError, ProviderError, ValueError) as error:
        print(str(error), file=sys.stderr)
    except (ImportError, OSError, EOFError):
        print("输入、文件、驱动或通信异常。请核对日志和扭矩释放状态。", file=sys.stderr)
    except KeyboardInterrupt:
        print("已中止，请确认机械臂支撑和扭矩释放状态。", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
