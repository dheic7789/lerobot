"""Manually confirmed first-step test for one SCS215 motor."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import re
import sys
from threading import Event
from time import monotonic
from types import ModuleType

from .preflight import JOINT_IDS, joint_issues, load_ranges, valid_bounds
from .robot import RealRobot, RobotError, ScsReader, check_cancel
from .strict_json import read_config


# First-step settings from the course's standalone joint test.
MAX_DELTA = 5
DURATION_MS = 600
SPEED = 220
POSITION_TOLERANCE = 1
SETTLE_TIMEOUT = 1.6


@dataclass(frozen=True)
class JogPlan:
    port: str
    joint: int
    before: tuple[int, ...]
    internal_limits: tuple[tuple[int, int], ...]
    target: int
    ranges: dict[int, tuple[int, int]]
    ranges_sha256: str

    @property
    def start(self):
        return self.before[self.joint - 1]

    @property
    def after(self):
        return self.before[:self.joint - 1] + (self.target,) + self.before[self.joint:]

    @property
    def confirmation(self):
        return f"MOVE {self.port} J{self.joint} {self.start}->{self.target}"

    def preview(self):
        return {
            "port": self.port, "joint": self.joint, "start_steps": self.start,
            "target_steps": self.target, "software_ranges_sha256": self.ranges_sha256,
            "preflight_joint_steps": self.before,
            "internal_limits": self.internal_limits,
            "duration_ms": DURATION_MS, "speed_register": SPEED,
        }


def check_joint(joint, ranges, expected_torque=0, *, min_voltage=None):
    jid = joint["id"]
    issues = [code for code in joint_issues(joint, ranges) if code != "torque_not_off"]
    if min_voltage is not None and "voltage_outside_window" in issues:
        voltage = joint.get("voltage_v")
        if isinstance(voltage, (int, float)) and not isinstance(voltage, bool) and float(min_voltage) <= float(voltage) <= 7.4:
            issues = [code for code in issues if code != "voltage_outside_window"]
    if joint["torque_register"] != expected_torque:
        issues.append("unexpected_torque")
    if issues:
        raise RobotError(
            "commission_precheck",
            f"关节 {jid} 检查失败：{', '.join(issues)}。回读位置 {joint['position_steps']} 步、"
            f"电压 {joint['voltage_v']:.1f} V、扭矩寄存器 {joint['torque_register']}。",
        )


def load_preflight_report(path: Path):
    return read_config(path)[0]


def checked_snapshot(report, ranges, digest):
    if (not isinstance(report, dict) or report.get("mode") != "real_read_only"
            or report.get("status") != "readings_ok" or report.get("software_ranges_checked") is not True
            or report.get("motion_enabled") is not False or report.get("issues") != []
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or report.get("software_ranges_sha256") != digest):
        raise ValueError("请选择用同一份软件范围生成且通过检查的只读体检报告。")
    recorded = report.get("software_ranges_steps")
    if isinstance(recorded, dict) and set(recorded) == {str(jid) for jid in JOINT_IDS}:
        recorded = {jid: recorded[str(jid)] for jid in JOINT_IDS}
    if (not isinstance(recorded, dict) or set(recorded) != set(JOINT_IDS)
            or any(not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                   or not valid_bounds(bounds) or tuple(bounds) != ranges[jid]
                   for jid, bounds in recorded.items())):
        raise ValueError("报告记录的软件范围与提供的范围文件不一致。")
    port = report.get("port")
    if not isinstance(port, str) or not re.fullmatch(r"COM[1-9][0-9]*", port, re.IGNORECASE):
        raise ValueError("体检报告必须包含明确的 COM 端口。")

    snapshot = report.get("snapshot")
    rows = (snapshot.get("joints") if isinstance(snapshot, dict)
            and snapshot.get("mode") == "real_read_only" else None)
    if not isinstance(rows, list) or len(rows) != len(JOINT_IDS):
        raise ValueError("体检报告缺少六关节回读。")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("关节回读格式无效。")
        jid = row.get("id")
        limits = row.get("internal_limits_steps")
        if (type(jid) is not int or jid not in JOINT_IDS or jid in by_id
                or type(row.get("position_steps")) is not int
                or type(row.get("torque_register")) is not int
                or type(row.get("voltage_v")) not in (int, float)
                or not isinstance(limits, list) or len(limits) != 2
                or any(type(value) is not int for value in limits)):
            raise ValueError("关节回读格式无效。")
        check_joint(row, ranges)
        by_id[jid] = row
    before = tuple(by_id[jid]["position_steps"] for jid in JOINT_IDS)
    limits = tuple(tuple(by_id[jid]["internal_limits_steps"]) for jid in JOINT_IDS)
    return port.upper(), before, limits


def make_plan(report, ranges, digest, joint, delta):
    if type(joint) is not int or joint not in range(1, 6):
        raise ValueError("首次点动支持 1–5 号关节。")
    if type(delta) is not int or not 1 <= abs(delta) <= MAX_DELTA:
        raise ValueError(f"点动幅度的绝对值须为 1–{MAX_DELTA} 步。")
    port, before, limits = checked_snapshot(report, ranges, digest)
    target = before[joint - 1] + delta
    low, high = ranges[joint]
    if not low <= target <= high:
        raise RobotError("commission_range", "点动目标超出软件范围。")
    return JogPlan(port.upper(), joint, before, limits, target, ranges.copy(), digest)


class CommissionBus:
    def __init__(self, serial_port, legacy):
        self._serial = serial_port
        # Keep explicitly injected register fakes. Course modules and raw
        # transports always use our checked wire reader, including trace proxies.
        if isinstance(legacy, ModuleType) or not hasattr(legacy, "_read_register"):
            legacy = ScsReader(legacy.arm_lib)
        self._legacy = legacy

    @property
    def voltage_warning_frames(self):
        return dict(getattr(self._legacy, "voltage_warnings", {}))

    def _read(self, joint, register, length):
        data = self._legacy._read_register(self._serial, joint, register, length)
        if data is None or len(data) != length:
            raise RobotError("telemetry_missing", f"关节 {joint} 回读不完整。")
        return int.from_bytes(data, "big")

    def read_joint(self, joint):
        warnings_before = self.voltage_warning_frames.get(joint, 0)
        position = self._read(joint, 0x38, 2)
        voltage = self._read(joint, 0x3E, 1)
        torque = self.read_torque(joint)
        limits = self._read(joint, 0x09, 4)
        row = {
            "id": joint, "position_steps": position, "voltage_v": voltage / 10,
            "torque_register": torque, "internal_limits_steps": (limits >> 16, limits & 0xFFFF),
        }
        if self.voltage_warning_frames.get(joint, 0) > warnings_before:
            row["voltage_warning"] = True
        return row

    def read_torque(self, joint):
        return self._read(joint, 0x28, 1)

    def read_goal(self, joint):
        return self._read(joint, 0x2A, 2)

    def _send(self, joint, params):
        frame = self._legacy.arm_lib.make_frame(joint, 0x03, params)
        self._serial.reset_input_buffer()
        if self._serial.write(frame) != len(frame):
            raise RobotError("commission_io", "舵机指令未完整写入。")
        # Write acknowledgements may be disabled. The register read verifies success.
        ack = self._serial.read(6)
        if ack and isinstance(self._legacy, ScsReader):
            self._legacy.payload(ack, joint, params[0], 0)

    def set_goal(self, joint, position, *, duration_ms=DURATION_MS, speed=SPEED):
        if type(duration_ms) is not int or not 0 <= duration_ms <= 5000:
            raise ValueError("舵机插补时长须在 0–5000 ms 内")
        if type(speed) is not int or not 0 <= speed <= 1000:
            raise ValueError("舵机目标速度须在 0–1000 内")
        payload = position.to_bytes(2, "big") + duration_ms.to_bytes(2, "big") + speed.to_bytes(2, "big")
        self._send(joint, [0x2A, *payload])

    def set_torque(self, joint, enabled):
        self._send(joint, [0x28, int(enabled)])

    def set_taught_targets(self, targets, *, duration_ms=DURATION_MS, speed=SPEED):
        """One synchronized SCS frame for an approved arm pose, or one jaw-only frame.

        The independent stage supervisor owns the position, limit, health and
        read-back checks. No broadcast is used to enable or release torque.
        """
        if type(duration_ms) is not int or not 0 <= duration_ms <= 5000:
            raise ValueError("舵机插补时长须在 0–5000 ms 内")
        if type(speed) is not int or not 0 <= speed <= 1000:
            raise ValueError("舵机目标速度须在 0–1000 内")
        if (not isinstance(targets,dict) or not targets
                or any(type(j) is not int or j not in JOINT_IDS or type(value) is not int
                       or not 0<=value<=1023 for j,value in targets.items())
                or (6 in targets and len(targets)>1)):
            raise ValueError("目标轴组合无效。")
        if len(targets)==1:
            joint,position = next(iter(targets.items()))
            self.set_goal(joint,position,duration_ms=duration_ms,speed=speed)
            return
        # Position, duration and speed occupy six bytes PER servo.
        params = [0x2A,6]
        for joint,value in sorted(targets.items()):
            params.extend((joint,*value.to_bytes(2,"big"),*duration_ms.to_bytes(2,"big"),
                           *speed.to_bytes(2,"big")))
        frame = self._legacy.arm_lib.make_frame(0xFE,0x83,params)
        self._serial.reset_input_buffer()
        if self._serial.write(frame)!=len(frame):
            raise RobotError("stage_io","示教目标写入不完整，必须复核现场。")


@contextmanager
def open_bus(port):
    driver = RealRobot(port)
    serial, legacy = driver._dependencies()
    with serial.Serial(driver.port, legacy.arm_lib.BAUDRATE, timeout=0.12, write_timeout=0.12) as serial_port:
        yield CommissionBus(serial_port, legacy)


def check_read_budget(cancel, deadline):
    check_cancel(cancel)
    if deadline is not None and monotonic() >= deadline:
        raise RobotError("commission_timeout", "未在限定时间内确认关节到位。")


def read_checked_joints(bus, plan, cancel, *, torque_on=False, target_may_move=False, deadline=None,
                        receipt=None):
    lowest_voltage = float("inf")
    def checked_sample(jid):
        nonlocal lowest_voltage
        check_read_budget(cancel, deadline)
        state = bus.read_joint(jid)
        if state["id"] != jid:
            raise RobotError("commission_stale", "关节编号与请求不一致。")
        if receipt is not None:
            voltage = state["voltage_v"]
            receipt["lowest_voltage_v"] = min(receipt.get("lowest_voltage_v", voltage), voltage)
            receipt["highest_voltage_v"] = max(receipt.get("highest_voltage_v", voltage), voltage)
            receipt.setdefault("last_readings", {})[str(jid)] = state
        check_joint(state, plan.ranges, expected_torque=int(torque_on and jid == plan.joint))
        if tuple(state["internal_limits_steps"]) != plan.internal_limits[jid - 1]:
            raise RobotError("commission_stale", f"关节 {jid} 的内部限位与体检不一致，请重新体检。")
        lowest_voltage = min(lowest_voltage, state["voltage_v"])
        return state["position_steps"]

    for jid, expected in zip(JOINT_IDS, plan.before, strict=True):
        is_target = jid == plan.joint
        actual = checked_sample(jid)
        if is_target:
            target_position = actual
        # Only an idle, non-commanded joint can be re-sampled. A persistent
        # one-count change is still a different pose, never a new baseline.
        if (not is_target and not torque_on and not target_may_move
                and abs(actual-expected) == 1):
            steps = [actual]
            if receipt is not None:
                receipt.setdefault("idle_rechecks", []).append(
                    {"joint":jid, "expected":expected, "steps":steps})
            for _ in range(2):
                cancel.wait(0.015)
                actual = checked_sample(jid)
                steps.append(actual)
                if actual != expected:
                    break
        if actual != expected and not (is_target and target_may_move):
            raise RobotError("commission_stale", f"J{jid} 体检 {expected} 步，复读 {actual} 步，请重新体检。")
    check_read_budget(cancel, deadline)
    return target_position, lowest_voltage


def release_checked(bus, joint, *, enable_attempted):
    """Also cover torque that may engage on a position write alone."""
    if not enable_attempted:
        try:
            # If the second sample changes, do not exit without a release.
            if bus.read_torque(joint) == 0 and bus.read_torque(joint) == 0:
                return
        except (OSError, RobotError, KeyboardInterrupt):
            pass  # Unknown state after a write: still attempt release.
    bus.set_torque(joint, False)
    if bus.read_torque(joint) != 0:
        raise RobotError("commission_release", "关节扭矩释放未确认。")


def execute_jog(bus, plan, cancel, *, receipt=None):
    if receipt is None:
        receipt = {}
    joint, target = plan.joint, plan.target
    read = partial(read_checked_joints, bus, plan, cancel, receipt=receipt)
    read()
    soft_low, soft_high = plan.ranges[joint]
    if not (1 <= abs(target - plan.start) <= MAX_DELTA and soft_low <= target <= soft_high):
        raise RobotError("commission_range", "点动目标超出允许范围。")

    lower, upper = sorted((plan.start, target))
    direction = 1 if target > plan.start else -1
    check_cancel(cancel)
    # A goal write can engage torque even before an explicit enable.
    # Protect the very first write, including a lost acknowledgment.
    receipt["before_hold"] = dict(receipt["last_readings"][str(joint)])
    receipt["phase"] = "hold"
    receipt["torque_release_confirmed"] = False
    try:
        receipt["hold_position_steps"] = plan.start
        bus.set_goal(joint, plan.start)
        receipt["hold_torque_register"] = bus.read_torque(joint)
        if receipt["hold_torque_register"] != 0:
            raise RobotError("commission_precheck", "写保持位置后检测到扭矩开启，已中止点动。")
        if bus.read_goal(joint) != plan.start:
            raise RobotError("commission_goal", "保持目标未得到回读确认。")
        read()
        check_cancel(cancel)
        receipt["phase"] = "enable"
        bus.set_torque(joint, True)
        read(torque_on=True)
        check_cancel(cancel)
        deadline = monotonic() + SETTLE_TIMEOUT
        receipt["phase"] = "move"
        bus.set_goal(joint, target)
        check_cancel(cancel)
        if bus.read_goal(joint) != target:
            raise RobotError("commission_goal", "点动目标未得到回读确认。")
        consecutive = 0
        while consecutive < 2:
            position, _ = read(torque_on=True, target_may_move=True, deadline=deadline)
            if not lower - POSITION_TOLERANCE <= position <= upper + POSITION_TOLERANCE:
                raise RobotError("commission_deviation", "关节偏离批准的点动区间。")
            reached = direction * (position - plan.start) > 0 and abs(position - target) <= POSITION_TOLERANCE
            consecutive = consecutive + 1 if reached else 0
            if consecutive < 2:
                cancel.wait(0.05)
    finally:
        try:
            release_checked(bus,joint,enable_attempted=receipt["phase"] != "hold")
            receipt["torque_release_confirmed"] = True
        except (OSError, RobotError, KeyboardInterrupt) as error:
            raise RobotError("commission_release", "关节扭矩释放未确认，请使用独立断电装置。") from error
    receipt["phase"] = "postcheck"
    receipt["position_before_release_steps"] = position
    try:
        released_position, _ = read(target_may_move=True)
        receipt["position_after_release_steps"] = released_position
        if not lower - POSITION_TOLERANCE <= released_position <= upper + POSITION_TOLERANCE:
            raise RobotError("commission_deviation", "释放后的关节位置超出点动区间。")
    except RobotError as error:
        if error.code == "stopped":
            raise
        raise RobotError("commission_postcheck", f"已回读扭矩释放，随后复核失败：{error}") from error
    except OSError as error:
        raise RobotError("commission_postcheck", "已回读扭矩释放，随后无法读取六轴状态。") from error
    return {**plan.preview(), "position_before_release_steps": position,
            "position_after_release_steps": released_position,
            "lowest_voltage_v": receipt["lowest_voltage_v"], "torque_released": True}


def run_confirmed(plan, output):
    started = monotonic()
    receipt = {
        **plan.preview(), "time_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed", "torque_release_confirmed": None,
    }
    try:
        with open_bus(plan.port) as bus:
            receipt.update(execute_jog(bus, plan, Event(), receipt=receipt))
        receipt["status"] = "completed"
    except RobotError as error:
        receipt["error"] = {"code": error.code, "message": str(error)}
        raise
    except KeyboardInterrupt:
        receipt["error"] = {"code": "stopped", "message": "点动已中止。"}
        raise
    except (OSError, ImportError):
        receipt["error"] = {"code": "commission_io", "message": "串口或驱动不可用。"}
        raise
    finally:
        receipt["seconds"] = round(monotonic() - started, 3)
        if output is not None:
            try:
                output.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
                output.flush()
            except OSError:
                print("点动结果文件未写完整，请以终端本次结果为准。", file=sys.stderr)
            finally:
                try:
                    output.close()
                except OSError:
                    print("点动结果文件关闭失败，请以终端本次结果为准。", file=sys.stderr)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description="JARVIS 单关节首次点动")
    parser.add_argument("action", choices=("plan", "execute"))
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--ranges-file", type=Path, required=True)
    parser.add_argument("--joint", type=int, required=True)
    parser.add_argument("--delta-steps", type=int, required=True)
    parser.add_argument("--result", type=Path, help="execute 的结果文件，必须使用新路径")
    args = parser.parse_args(argv)
    if args.action == "plan" and args.result is not None:
        parser.error("--result 仅适用于 execute")
    try:
        ranges, digest = load_ranges(args.ranges_file)
        report = load_preflight_report(args.preflight_report)
        plan = make_plan(report, ranges, digest, args.joint, args.delta_steps)
        print(json.dumps(plan.preview(), ensure_ascii=False, indent=2))
        if args.action == "plan":
            return 0
        if not sys.stdin.isatty():
            raise ValueError("实机点动需要现场人员在交互终端确认。")
        print("确认臂体已全程支撑、运动区已清空、可立即独立断电，再输入下列指定动作。")
        if input(plan.confirmation + "\n> ").strip() != plan.confirmation:
            raise ValueError("未确认具体动作。")
        try:
            output = args.result.open("x", encoding="utf-8") if args.result is not None else None
        except OSError as error:
            raise ValueError("点动结果文件无法创建，请指定现有目录下的新文件。") from error
        result = run_confirmed(plan, output)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, RobotError) as error:
        print(str(error), file=sys.stderr)
    except (OSError, ImportError, EOFError):
        print("配置或串口不可用，点动未确认完成。", file=sys.stderr)
    except KeyboardInterrupt:
        print("点动已中止。", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
