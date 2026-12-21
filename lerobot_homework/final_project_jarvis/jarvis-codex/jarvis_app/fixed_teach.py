"""固定工位只读示教采集与笔座视觉参考标定工具。

严格只读：绝不向舵机写入任何目标位置、扭矩或 EEPROM。
默认离线（--status / --init / --dry-run 不打开串口和相机）。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from threading import Event
from time import sleep
from uuid import uuid4

_VENV_SITE = Path(__file__).resolve().parents[2] / ".venv/Lib/site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.append(str(_VENV_SITE))

from .commission import checked_snapshot
from .fixed_camera import FixedCamera
from .fixed_rig import (
    DEFAULT_OBSERVE_EVIDENCE,
    DEFAULT_RANGES,
    DEFAULT_RIG_PATH,
    ENDING_KEYS,
    POSE_NAME_RE,
    compile_fixed_routes,
    init_rig_from_observation,
    load_fixed_rig,
    normalize_mode,
    parse_fixed_rig,
    status_summary,
)
from .preflight import capture, load_ranges
from .robot import RealRobot, RobotError
from .strict_json import read_config


def record_groups() -> dict[str, list[tuple[str, str]]]:
    groups: dict[str, list[tuple[str, str]]] = {
        "pen": [
            ("pen_up", "空爪移到横放笔座正上方（留出安全高度）"),
            ("pen_open", "空爪垂直下降，两指正好在笔杆两侧且不碰桌面"),
            ("pen_hold", "保持 J1–J5 不动，仅轻轻合拢夹爪 J6 夹稳笔杆"),
        ],
        "piano": [
            ("piano_view", "空爪转向玩具琴，让琴键入镜且位于琴键上方安全高度"),
            *[
                item
                for k in ENDING_KEYS
                for item in (
                    (f"key{k}_up", f"空爪移到第 {'i' if k == 8 else k} 键正上方悬空"),
                    (f"key{k}_down", f"空爪垂直按下第 {'i' if k == 8 else k} 键发声位置"),
                )
            ],
        ],
        "scan": [
            ("scan_pen", "可选：仅当空爪观察位看不到笔座时，轻转 J1 让笔座入镜"),
            ("scan_piano", "可选：仅当空爪观察位看不到琴时，轻转 J1 让琴入镜"),
        ],
    }
    for n in range(1, 10):
        groups[f"cell{n}"] = [
            (f"cell{n}_a_up", f"持笔移到第 {n} 格短横左端正上方（笔尖离纸）"),
            (f"cell{n}_a_down", f"持笔垂直落笔到第 {n} 格短横左端（约居中偏左，长约格宽 25%）"),
            (f"cell{n}_b_down", f"持笔水平滑动到第 {n} 格短横右端（笔尖贴纸）"),
            (f"cell{n}_b_up", f"持笔从第 {n} 格短横右端垂直抬起（笔尖离纸）"),
        ]
    groups["cells_rest"] = [item for n in (1, 2, 3, 4, 6, 7, 8, 9) for item in groups[f"cell{n}"]]
    for k in range(1, 9):
        lbl = "i" if k == 8 else str(k)
        groups[f"key{k}"] = [
            (f"key{k}_up", f"空爪移到第 {lbl} 键正上方悬空"),
            (f"key{k}_down", f"空爪垂直按下第 {lbl} 键发声位置"),
        ]
    return groups


def resolve_record_items(target: str) -> list[tuple[str, str]]:
    groups = record_groups()
    if target in groups:
        return groups[target]
    if POSE_NAME_RE.fullmatch(target):
        return [(target, f"手扶到固定工位 {target} 并稳固支撑")]
    raise ValueError(f"不支持的采集组或点位名称：{target}")


def sample_stable_pose(robot, ranges, digest, *, retries: int = 3, delay: float = 0.15) -> tuple[str, list[int], list[list[int]]]:
    """只读连续采样 3 次，确认 6 轴静止（最大波动 <= 1 步）且全轴在软件范围内、扭矩为 0。"""
    readings = []
    port_ref = None
    limits_ref = None
    for idx in range(retries):
        report = capture(robot, ranges, digest)
        port, pos, limits = checked_snapshot(report, ranges, digest)
        if port_ref is None:
            port_ref, limits_ref = port, limits
        elif port != port_ref or limits != limits_ref:
            raise ValueError("连续采样期间串口或内部限位发生变化，请检查硬件连接")
        readings.append(pos)
        if idx + 1 < retries and delay > 0:
            sleep(delay)
    spread = [max(col) - min(col) for col in zip(*readings, strict=True)]
    if max(spread) > 1:
        raise ValueError(f"连续 {retries} 次采样臂体仍在晃动（最大波动 {max(spread)} 步，各轴 {spread}），请扶稳后重试")
    return port_ref, list(readings[-1]), [[lo, hi] for lo, hi in limits_ref]


def _atomic_save_rig(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = path.with_name(f"{path.stem}.bak-{stamp}-{uuid4().hex[:6]}.json")
        with backup.open("x", encoding="utf8") as bf:
            bf.write(path.read_text(encoding="utf8"))
            bf.flush()
            os.fsync(bf.fileno())
    tmp = path.with_name(f"{path.name}.{uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("x", encoding="utf8") as tf:
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def upsert_pose_in_rig(
    rig_path: Path,
    name: str,
    position: list[int],
    port: str,
    limits: list[list[int]],
    ranges_path: Path = DEFAULT_RANGES,
    *,
    overwrite: bool = False,
) -> dict:
    """增量写入一个经校验的示教点，先全表 parse_fixed_rig 校验通过后再落盘。"""
    ranges, digest = load_ranges(ranges_path)
    if rig_path.exists():
        data, _ = read_config(rig_path)
        if not isinstance(data, dict):
            raise ValueError("已有示教文件根节点必须为 JSON 对象")
    else:
        data = {
            "kind": "fixed_desk_rig",
            "version": 1,
            "workcell": {
                "port": port.upper(),
                "internal_limits": limits,
                "software_ranges_sha256": digest,
            },
            "poses": {},
            "pen_ref": None,
        }
    wc = data.get("workcell")
    if not isinstance(wc, dict):
        raise ValueError("已有示教文件缺少有效 workcell 配置")
    if str(wc.get("port", "")).upper() != port.upper() or wc.get("internal_limits") != limits:
        raise ValueError("新采点的串口或内部限位与已有示教表不一致")
    raw_poses = data.get("poses")
    if not isinstance(raw_poses, dict):
        raise ValueError("已有示教文件 poses 字段格式无效")
    poses = dict(raw_poses)
    if name in poses and not overwrite:
        raise ValueError(f"点位 {name} 已存在，如需更新请加 --overwrite")
    poses[name] = [int(v) for v in position]
    updated = {**data, "poses": poses}
    parse_fixed_rig(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_pen_ref_in_rig(
    rig_path: Path,
    roi_xywh: tuple[int, int, int, int],
    detected: dict,
    ranges_path: Path = DEFAULT_RANGES,
    *,
    max_center_px: float = 35.0,
    max_angle_deg: float = 15.0,
) -> dict:
    ranges, digest = load_ranges(ranges_path)
    data, _ = read_config(rig_path)
    if not isinstance(data, dict):
        raise ValueError("已有示教文件根节点必须为 JSON 对象")
    if (
        not isinstance(detected, dict)
        or "center_px" not in detected
        or "axis_deg" not in detected
        or not isinstance(detected["center_px"], (list, tuple))
        or len(detected["center_px"]) != 2
    ):
        raise ValueError("笔杆检测结果缺少有效 center_px 或 axis_deg")
    updated = {
        **data,
        "pen_ref": {
            "roi_xywh": [int(v) for v in roi_xywh],
            "center_px": [round(float(detected["center_px"][0]), 2), round(float(detected["center_px"][1]), 2)],
            "axis_deg": round(float(detected["axis_deg"]), 2),
            "max_center_px": float(max_center_px),
            "max_angle_deg": float(max_angle_deg),
        },
    }
    parse_fixed_rig(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def _parse_roi_text(text: str) -> tuple[int, int, int, int]:
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI 须为 x,y,w,h 四个整数")
    return parts[0], parts[1], parts[2], parts[3]


def _print_status(rig_path: Path, ranges_path: Path):
    book = load_fixed_rig(rig_path, ranges_path)
    summary = status_summary(book)
    print(f"示教文件：{rig_path}  端口：{summary['port']}  已采点位：{summary['pose_count']}")
    print("笔座参考 pen_ref：" + ("已标定" if summary["has_pen_ref"] else "未标定（需运行 --pen-ref）"))
    for mode, info in summary["readiness"].items():
        if info["ready"]:
            print(f"  [就绪] {mode}")
        else:
            gaps = []
            if info["missing_pen_ref"]:
                gaps.append("缺 pen_ref")
            if info["missing_poses"]:
                head = ", ".join(info["missing_poses"][:5])
                tail = f" 等共 {len(info['missing_poses'])} 个点" if len(info["missing_poses"]) > 5 else ""
                gaps.append(f"缺 {head}{tail}")
            print(f"  [待补] {mode}: {'；'.join(gaps)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS 固定工位只读示教采集向导（绝不驱动机械臂）", allow_abbrev=False)
    parser.add_argument("--rig", type=Path, default=DEFAULT_RIG_PATH)
    parser.add_argument("--ranges", type=Path, default=DEFAULT_RANGES)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init", action="store_true", help="从已核对的 16:18 空爪观察位记录初始化 fixed_rig.json")
    action.add_argument("--status", action="store_true", help="离线检查各阶段示教完备度")
    action.add_argument("--dry-run", metavar="MODE", help="离线预演指定模式（pen/cell5/piano_win/round 等）的编译路径")
    action.add_argument("--record", metavar="GROUP_OR_POSE", help="分组或单点只读采集（需配合 --read-only --port COM3）")
    action.add_argument("--pen-ref", action="store_true", help="用腕部相机标定笔座参考 pen_ref（只读相机，不碰串口）")
    parser.add_argument("--obs-file", type=Path, default=DEFAULT_OBSERVE_EVIDENCE)
    parser.add_argument("--port")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的同名点位")
    parser.add_argument("--roi", help="手动指定笔座 ROI：x,y,w,h（用于 --pen-ref）")
    args = parser.parse_args(argv)

    try:
        if args.init:
            if args.rig.exists() and not args.overwrite:
                raise ValueError(f"{args.rig} 已存在，为保护现有示教未覆盖（如需重建请另指定 --rig 或加 --overwrite）")
            data = init_rig_from_observation(args.obs_file, args.ranges)
            _atomic_save_rig(args.rig, data)
            print(f"已从 {args.obs_file.name} 初始化 {args.rig}，board_view_empty = {data['poses']['board_view_empty']}")
            _print_status(args.rig, args.ranges)
            return 0

        if args.status:
            _print_status(args.rig, args.ranges)
            return 0

        if args.dry_run:
            mode = normalize_mode(args.dry_run)
            book = load_fixed_rig(args.rig, args.ranges)
            routes = compile_fixed_routes(book, mode=mode)
            if (mode in ("pen", "round") or mode.startswith("cell")) and book.pen_ref is None:
                raise ValueError(f"模式 {mode} 缺少笔座参考 pen_ref，请先运行 --pen-ref 标定")
            print(f"离线编译通过：{mode}（端口 {book.port}）")
            if routes.pickup:
                print(f"  取笔：{len(routes.pickup)} 步，放笔：{len(routes.putback)} 步")
            drawn = [(i + 1, len(p)) for i, p in enumerate(routes.draws) if p]
            if drawn:
                print("  短横：" + ", ".join(f"第{c}格({s}步)" for c, s in drawn))
            if routes.keys:
                print(f"  转向琴：{len(routes.to_piano)} 步，按键：" + ", ".join(f"key{k}({len(p)}步)" for k, p in routes.keys.items()))
            print("未打开串口、相机或舵机。")
            return 0

        if args.pen_ref:
            if not args.rig.exists():
                raise ValueError("请先运行 --init 初始化 fixed_rig.json")
            from .wrist_view import WristView
            import cv2

            view = WristView().start()
            try:
                print("正在等待腕部相机画面（按 Ctrl+C 中止）…")
                cancel = Event()
                frame = None
                for f in view._fresh(cancel, 10):
                    frame = f.copy()
                    break
                if frame is None:
                    raise ValueError("未收到腕部相机画面")
                if args.roi:
                    roi = _parse_roi_text(args.roi)
                else:
                    h, w = frame.shape[:2]
                    print("请在弹出窗口用鼠标框选笔座区域（需完整包含粗黑笔并留余量），按回车确认，按 C 取消。")
                    x, y, rw, rh = cv2.selectROI("Select Pen Holder ROI", frame, showCrosshair=True, fromCenter=False)
                    cv2.destroyWindow("Select Pen Holder ROI")
                    if rw < 16 or rh < 16:
                        raise ValueError("未选择有效笔座 ROI")
                    roi = (int(x), int(y), int(rw), int(rh))
                cam = FixedCamera(view, cancel, timeout=8)
                detected = cam.locate_pen(roi)
                save_pen_ref_in_rig(args.rig, roi, detected, args.ranges)
                print(f"笔座参考 pen_ref 已保存：ROI={roi}, center={detected['center_px']}, axis={detected['axis_deg']}°")
                return 0
            finally:
                view.close()

        if args.record:
            if not (args.read_only and args.port):
                parser.error("--record 必须显式指定 --read-only 和 --port COM3")
            if not args.rig.exists():
                raise ValueError("请先运行 --init 初始化 fixed_rig.json（自动导入空爪观察位）")
            items = resolve_record_items(args.record)
            ranges, digest = load_ranges(args.ranges)
            robot = RealRobot(args.port)
            print(f"只读采集模式（绝不上扭矩、绝不写电机）：共 {len(items)} 个点位。")
            for name, desc in items:
                book = load_fixed_rig(args.rig, args.ranges)
                if book.has(name) and not args.overwrite:
                    print(f"[保留已有] {name} = {list(book.at(name))}")
                    continue
                while True:
                    ans = input(f"\n请手扶到 {name}（{desc}）。扶稳后输入 OK 采集，SKIP 跳过，Q 退出 > ").strip().upper()
                    if ans == "Q":
                        print("已退出采集。")
                        return 0
                    if ans == "SKIP":
                        print(f"[跳过] {name}")
                        break
                    if ans != "OK":
                        continue
                    try:
                        port, pos, limits = sample_stable_pose(robot, ranges, digest)
                        upsert_pose_in_rig(args.rig, name, pos, port, limits, args.ranges, overwrite=args.overwrite)
                        print(f"[已保存] {name} = {pos}")
                        break
                    except (ValueError, RobotError) as err:
                        print(f"采集未通过：{err}（可调整姿态后重试）")
            print("\n当前示教完备度：")
            _print_status(args.rig, args.ranges)
            return 0
    except (ValueError, RobotError, OSError, KeyboardInterrupt) as err:
        print(f"操作中止：{err}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
