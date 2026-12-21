"""Read-only snapshot and checks for the SCS215 course workcell."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from .robot import RobotError
from .strict_json import read_config

JOINT_IDS = range(1, 7)
SCS215_STEPS = range(1024)
VOLTAGE_WINDOW_V = (5.5, 7.4)


def load_ranges(path: Path):
    try:
        source, raw = read_config(path)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError("无法读取软件关节范围 JSON") from error
    if not isinstance(source, dict) or set(source) != {str(joint) for joint in JOINT_IDS}:
        raise ValueError("软件关节范围必须包含 1–6 号关节")
    ranges = {}
    for joint in JOINT_IDS:
        item = source[str(joint)]
        if not isinstance(item, dict):
            raise ValueError(f"关节 {joint} 的软件范围格式无效")
        bounds = item.get("min_step"), item.get("max_step")
        if not valid_bounds(bounds):
            raise ValueError(f"关节 {joint} 的软件范围需要有效整数端点")
        ranges[joint] = bounds
    return ranges, sha256(raw).hexdigest()


def valid_bounds(bounds):
    low, high = bounds
    return (type(low) is int and type(high) is int
            and low in SCS215_STEPS and high in SCS215_STEPS and low < high)


def capture(backend, ranges=None, ranges_sha256=None):
    report = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "mode": backend.mode,
        "motion_enabled": False,
        "software_ranges_sha256": ranges_sha256,
        "software_ranges_checked": False,
        "issues": [],
    }
    if backend.mode == "real_read_only":
        report["port"] = backend.port
    try:
        snapshot = backend.state()
    except RobotError as error:
        report.update(status="read_failed", error={"code": error.code, "message": str(error)})
        return report
    report["snapshot"] = snapshot
    if backend.mode == "mock":
        report["status"] = "mock_only"
        return report

    report["voltage_window_v"] = VOLTAGE_WINDOW_V
    voltages = [joint["voltage_v"] for joint in snapshot["joints"]]
    report["voltage_min_v"] = min(voltages)
    report["voltage_max_v"] = max(voltages)
    report["software_ranges_checked"] = ranges is not None
    if ranges is not None:
        report["software_ranges_steps"] = ranges
    for joint in snapshot["joints"]:
        for code in joint_issues(joint, ranges):
            report["issues"].append({"joint_id": joint["id"], "code": code})
    if report["issues"]:
        report["status"] = "needs_attention"
    elif ranges is None:
        report["status"] = "ranges_unchecked"
    else:
        report["status"] = "readings_ok"
    return report


def joint_issues(joint, ranges):
    position = joint["position_steps"]
    low, high = joint["internal_limits_steps"]
    if not VOLTAGE_WINDOW_V[0] <= joint["voltage_v"] <= VOLTAGE_WINDOW_V[1]:
        yield "voltage_outside_window"
    if joint["torque_register"] != 0:
        yield "torque_not_off"
    if not valid_bounds((low, high)):
        yield "invalid_internal_limits"
    elif not low <= position <= high:
        yield "position_outside_internal_limits"
    if ranges is not None:
        soft_low, soft_high = ranges[joint["id"]]
        if not low <= soft_low < soft_high <= high:
            yield "software_range_outside_internal_limits"
        if not soft_low <= position <= soft_high:
            yield "position_outside_software_range"


def save_report(path: Path, report):
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    try:
        with path.open("x", encoding="utf-8") as output:
            output.write(serialized)
    except OSError as error:
        raise ValueError("报告未能保存。请确认目标目录可用并使用新文件名") from error


def run(port, ranges_path, output_path):
    from .robot import MockRobot, RealRobot

    if output_path is not None:
        if output_path.exists():
            raise ValueError("报告路径已存在，请指定新的文件名")
        if not output_path.parent.is_dir():
            raise ValueError("报告目录不存在")
    ranges, digest = load_ranges(ranges_path) if ranges_path is not None else (None, None)
    report = capture(RealRobot(port) if port is not None else MockRobot(), ranges, digest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if output_path is not None:
        save_report(output_path, report)
    return {"read_failed": 2, "needs_attention": 1}.get(report["status"], 0)
