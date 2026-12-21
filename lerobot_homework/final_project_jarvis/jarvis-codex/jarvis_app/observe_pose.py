"""Raw empty-jaw observation evidence. Never a motion target or a teaching book."""
import argparse
from datetime import datetime
from pathlib import Path
from time import sleep

from .preflight import capture, save_report
from .robot import RealRobot


def collect(robot):
    result = dict(name="board_view_empty", motion_enabled=False, samples=[],
                  status="preflight_failed", approved_for_motion=False)
    for i in range(8):
        report = capture(robot)
        result["samples"].append(report)
        if report["status"] != "ranges_unchecked":
            result["status"] = report["status"]
            break
        if i >= 3:
            rows = [[j["position_steps"] for j in r["snapshot"]["joints"]]
                    for r in result["samples"][-3:]]
            result["spread_steps"] = [max(v)-min(v) for v in zip(*rows)]
            if rows[0] == rows[1] == rows[2]:
                result.update(status="stable_read_only", positions=rows[1])
                break
            result["status"] = "unstable_read_only"
        sleep(.18)
    return result


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--port")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--read-only",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if bool(args.port) != args.read_only:
        parser.error("只读采集需同时指定 --read-only 和 --port")
    if not args.read_only:
        print("空爪观察位，只读预检后连续三次核对六轴。离线未连接设备。")
        return
    from serial.tools.list_ports import comports
    if args.port.upper() not in {p.device.upper() for p in comports()}:
        parser.error("指定端口未连接")
    root = Path(__file__).resolve().parents[1]/"runtime"/"chess-rig"/"observations"
    root.mkdir(parents=True,exist_ok=True)
    path = root/datetime.now().strftime("board_view_empty-%Y%m%d-%H%M%S-%f.json")
    result = collect(RealRobot(args.port))
    save_report(path,result)
    print(path.name, result["status"], result.get("positions"), result.get("spread_steps"))
    if result["status"] != "stable_read_only":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
