"""Build a teaching book from explicit read-only reports of the current rig. Offline only."""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..commission import checked_snapshot
from ..preflight import JOINT_IDS, load_ranges, save_report, valid_bounds
from ..record_poses import binding
from ..robot import RobotError
from ..strict_json import read_config
from .sheet import fingerprint

NAMES = re.compile(
    r"park|key[1-8]_(?:up|down)|pad[1-3]_(?:ball|block)_(?:up|open|hold)|(?:left|right)_(?:up|open)"
    r"|pen_(?:up|open|hold)|board_view|piano_view|(?:carry|turn)[1-9]|cell[1-9]_[abcd]_(?:up|down)"
)
MARGIN = 8
GRIP_DRIFT = 2
KINDS = {"球": "ball", "方块": "block"}
BOXES = {"左": "left", "右": "right"}


@dataclass(frozen=True)
class Book:
    port: str
    limits: tuple[tuple[int, int], ...]
    ranges: tuple[tuple[int, int], ...]
    digest: str
    poses: MappingProxyType
    identity: str

    def at(self, name):
        if name not in self.poses:
            raise ValueError(f"还缺少 {name} 的现场示教。")
        return self.poses[name]

    def live_match(self, report):
        ranges = dict(zip(JOINT_IDS, self.ranges, strict=True))
        port, start, limits = checked_snapshot(report, ranges, self.digest)
        if port != self.port or limits != self.limits or start != self.at("park"):
            raise ValueError("串口、内部限位或六轴起点与示教停靠位不一致。")
        return start


def _check_point(name, values, ranges):
    if (
        not isinstance(name, str)
        or not NAMES.fullmatch(name)
        or not isinstance(values, list)
        or len(values) != 6
        or any(type(v) is not int for v in values)
    ):
        raise ValueError("示教标签或六轴读数格式错误。")
    for j, value in enumerate(values, 1):
        lo, hi = ranges[j]
        if not lo + MARGIN <= value <= hi - MARGIN:
            raise ValueError(f"{name} 的 J{j} 距范围边界不足 {MARGIN} 步，请重新核对示教。")


def parse_book(data, ranges, digest):
    if (
        not isinstance(data, dict)
        or set(data) != {"kind", "version", "source", "workcell", "poses"}
        or data.get("kind") != "stage_teaching"
        or data.get("source") != "read_only_reports"
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("需要由同机只读报告生成的任务示教表。")
    source = data["workcell"]
    if (
        not isinstance(source, dict)
        or set(source) != {"port", "internal_limits", "software_ranges_sha256"}
        or source["software_ranges_sha256"] != digest
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or not isinstance(source["port"], str)
        or not re.fullmatch(r"COM[1-9][0-9]*", source["port"])
    ):
        raise ValueError("任务示教表与软件范围不一致，或缺少串口信息。")
    raw_limits = source["internal_limits"]
    if (
        not isinstance(raw_limits, list)
        or len(raw_limits) != 6
        or any(not isinstance(p, list) or len(p) != 2 or not valid_bounds(p) for p in raw_limits)
    ):
        raise ValueError("示教内部限位格式无效。")
    for j, (lo, hi) in enumerate(raw_limits, 1):
        if not lo <= ranges[j][0] < ranges[j][1] <= hi:
            raise ValueError("软件范围必须在示教内部限位之内。")
    raw = data["poses"]
    if not isinstance(raw, dict) or "park" not in raw:
        raise ValueError("必须先记录 park 停靠位。")
    for name, values in raw.items():
        _check_point(name, values, ranges)
    positions = set()
    for name, values in raw.items():
        if name.endswith("_hold"):
            continue
        held = name.startswith(("cell","carry")) or name == "board_view"
        if held and "pen_hold" not in raw:
            raise ValueError("请先记录横放笔杆的夹持位置 pen_hold。")
        grip = raw["pen_hold" if held else "park"][5]
        if abs(values[5] - grip) > GRIP_DRIFT:
            raise ValueError(f"{name} 的夹爪开度与停靠位不一致，请核对工具与示教。")
        if name.startswith("key") and name.endswith("_down"):
            p = tuple(values[:5])
            if p in positions:
                raise ValueError("不同琴键不能使用重复的按下位置。")
            positions.add(p)
    return Book(
        source["port"],
        tuple(map(tuple, raw_limits)),
        tuple(ranges[j] for j in JOINT_IDS),
        digest,
        MappingProxyType({k: tuple(v) for k, v in raw.items()}),
        fingerprint(data),
    )


def build(reports, ranges, digest, previous=None):
    result = {
        "kind": "stage_teaching",
        "version": 1,
        "source": "read_only_reports",
        "workcell": None,
        "poses": {},
    }
    if previous is not None:
        parse_book(previous, ranges, digest)
        result.update(workcell=previous["workcell"], poses=dict(previous["poses"]))
    for name, report in reports:
        if not NAMES.fullmatch(name) or name in result["poses"]:
            raise ValueError("示教标签无效或重复。请另存新表，避免覆盖现有示教。")
        port, position, limits = checked_snapshot(report, ranges, digest)
        current = binding(port, limits, digest)
        if result["workcell"] is not None and result["workcell"] != current:
            raise ValueError("示教报告来自不同端口、内部限位或软件范围。")
        result["workcell"] = current
        result["poses"][name] = list(position)
    parse_book(result, ranges, digest)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ranges-file", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--record", nargs=2, action="append", metavar=("NAME", "READ_JSON"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        ranges, digest = load_ranges(args.ranges_file)
        reports = ((name, read_config(Path(path))[0]) for name, path in args.record)
        data = build(reports, ranges, digest, read_config(args.previous)[0] if args.previous else None)
        save_report(args.output, data)
        print(f"已记录 {len(data['poses'])} 个示教位置。未访问串口。")
        return 0
    except (ValueError, RobotError) as error:
        print(str(error), file=sys.stderr)
    except OSError:
        print("报告或输出文件不可用，请核对路径。", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
