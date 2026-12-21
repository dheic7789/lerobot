"""Build an offline pose profile from separately recorded read-only snapshots."""
import argparse
from pathlib import Path
import sys

from .commission import MAX_DELTA, checked_snapshot, load_preflight_report
from .motion_plan import POSE_LABELS, parse_profile
from .preflight import load_ranges, save_report
from .robot import RobotError


def binding(port, limits, digest):
    return {"port": port, "internal_limits": [list(pair) for pair in limits],
            "software_ranges_sha256": digest}


def build(snapshots, ranges, digest):
    poses = {}
    source = None
    for name, report in snapshots.items():
        port, position, limits = checked_snapshot(report, ranges, digest)
        current = binding(port, limits, digest)
        if source is not None and current != source:
            raise ValueError("各工位的串口、内部限位或软件范围不一致。")
        if position in poses.values():
            raise ValueError("两个工位的六轴位置完全相同。")
        source = current
        poses[name] = list(position)
    if len(poses) < 2 or "home" not in poses:
        raise ValueError("需要原位和至少一个其他工位。")
    result = {"version": 1, "source": "recorded", "origin": "home", "max_step": MAX_DELTA,
              "joint_limits": {str(j): {"min_step": lo, "max_step": hi} for j,(lo,hi) in ranges.items()},
              "poses": poses, "workcell": source}
    parse_profile(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ranges-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for name in POSE_LABELS:
        parser.add_argument("--"+name, type=Path, required=name=="home")
    args = parser.parse_args(argv)
    try:
        reports = {name: load_preflight_report(getattr(args, name)) for name in POSE_LABELS
                   if getattr(args, name) is not None}
        profile = build(reports, *load_ranges(args.ranges_file))
        save_report(args.output, profile)
        print("已离线生成工位文件。请人工核对工位名称、当前装配与可达空间。")
        return 0
    except (OSError, ValueError, RobotError) as error:
        print("无法生成工位：" + ("文件不可用" if isinstance(error, OSError) else str(error)), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
