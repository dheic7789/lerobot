"""观察位 5 点视觉平面只读标定向导与单窗口标定面板。

严格只读：绝不向舵机写入任何目标位置、扭矩或 EEPROM。
支持：
1. 离线 CLI：`--init`、`--status`、`--dry-run MODE`
2. 供 ChessDesk 单窗口嵌入的 `PlaneCalibratePanel`（冻结观察帧点选 5 像素 -> 手扶持笔只读采关节 -> 抓笔参考 -> 2 键琴高参考）
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
import math
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

_VENV_SITE = Path(__file__).resolve().parents[2] / ".venv/Lib/site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.append(str(_VENV_SITE))

from .fixed_rig import DEFAULT_OBSERVE_EVIDENCE, DEFAULT_RANGES
from .fixed_teach import _atomic_save_rig, sample_stable_pose
from .fixed_vision import locate_pen
from .pen_preview import _foreground
from .piece_vision import sample_piece_profile
from .piece_colors import COLORS
from .plane_map import (
    ANCHOR_ORDER,
    CORNER_ORDER,
    DEFAULT_PLANE_RIG_PATH,
    DEFAULT_RESOLUTION,
    OBSERVE_TRIM_MAX_STEPS,
    PlaneMapper,
    ROOT,
    cell_center_from_grid,
    init_visual_plane_from_observation,
    load_visual_plane,
    normalize_plane_mode,
    parse_visual_plane,
    plan_cell_dash,
    plan_dynamic_pen,
    plan_dynamic_piano_key,
    plan_dynamic_piece_move,
    plan_victory_sweep,
    plane_status_summary,
    validate_workspace_pixels,
)
from .preflight import load_ranges
from .robot import RealRobot, RobotError
from .strict_json import decode, read_config

DEFAULT_OBSERVATION_DIR = ROOT / "runtime/chess-rig/observations"

ANCHOR_LABELS = {
    "tl": "1.左上 TL",
    "tr": "2.右上 TR",
    "br": "3.右下 BR",
    "bl": "4.左下 BL",
    "center": "5.中心 C",
}


def find_latest_observation_png(obs_dir: Path | None = None) -> Path:
    """查找 1b 观察位保持阶段落盘的最新原图 PNG（empty-return-*-hold-*.png）。"""
    folder = DEFAULT_OBSERVATION_DIR if obs_dir is None else Path(obs_dir)
    if not folder.is_dir():
        raise ValueError(f"观察位截图目录不存在：{folder}")
    candidates = [p for p in folder.glob("empty-return-*-hold-*.png") if p.is_file()]
    if not candidates:
        raise ValueError("尚未找到 1b 观察位截图（请先运行一次 1b 实机回位或使用实时「冻结观察帧」）")
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return candidates[0]


def load_bgr_image(path: Path) -> np.ndarray:
    """兼容 Windows 中文路径加载 BGR 图像。"""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"图像文件不存在：{p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"图像文件为空：{p.name}")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"无法解码彩色图像：{p.name}")
    return img


def load_fixed_piece_frame(book, obs_dir=None):
    """Use only the latest completed, released 1b run for the active observation pose."""
    from .commission import checked_snapshot
    from .return_view import HOLD_JITTER_TOL
    folder = DEFAULT_OBSERVATION_DIR if obs_dir is None else Path(obs_dir)
    log = max((p for p in folder.glob("empty-return-*.jsonl") if not p.name.endswith(".wire.jsonl")),
              key=lambda p:p.name, default=None)
    if log is None:
        raise ValueError("请先用 1b 固定观察位并保存画面")
    rows = [decode(line) for line in log.read_text(encoding="utf8").splitlines() if line.strip()]
    if (len(rows) < 3 or rows[-1].get("status") != "calibration_frame"
            or rows[-2].get("status") != "released" or rows[-2].get("torque_release_confirmed") is not True):
        raise ValueError("最近一次 1b 没有成功保存固定标定帧并确认释放，不能使用旧图")
    port, _, limits = checked_snapshot(rows[0].get("report"), book.ranges_map, book.digest)
    info = rows[-1]
    if (port != book.port or limits != book.limits or info.get("target") != list(book.observe_pose)
            or rows[-2].get("target", [])[:5] != list(book.observe_pose[:5])):
        raise ValueError("1b 的设备或观察位与当前标定不符")
    poses = info.get("samples")
    if (not isinstance(poses, list) or len(poses) != 3 or any(
            not isinstance(p,list) or len(p)!=6 or any(type(x) is not int for x in p) for p in poses)
            or info.get("actual") != poses[1]
            or any(max(col)-min(col)>HOLD_JITTER_TOL for col in zip(*poses, strict=True))):
        raise ValueError("1b 保持期间关节读数不稳定")
    max_diff = max(abs(x - y) for x, y in zip(poses[1], book.observe_pose, strict=True))
    if max_diff > OBSERVE_TRIM_MAX_STEPS:
        raise ValueError(
            f"1b 实际观察位超出可微调范围，不能套用此帧（最大偏差 {max_diff} 步 > {OBSERVE_TRIM_MAX_STEPS} 步）"
        )
    path = log.with_name(log.stem+"-calibration.png")
    if info.get("snapshot_png") != path.name or sha256(path.read_bytes()).hexdigest() != info.get("image_sha256"):
        raise ValueError("1b 标定帧与关节记录不匹配")
    frame = load_bgr_image(path)
    if tuple(reversed(frame.shape[:2])) != book.resolution:
        raise ValueError("1b 标定帧的分辨率已变化")
    return frame, poses[1]


def left_pick_frame(rig_path, book):
    """Use a P2 observation only after a verified release at source hover."""
    if not book.piece_grasp or not book.mapper or not book.piece_view_actual:
        raise ValueError("请先完成观察位和棋子参考")
    folder = Path(rig_path).parent / "sessions"
    logs = sorted(p for p in folder.glob("plane-piece_cell*-*.jsonl") if not p.name.endswith(".wire.jsonl"))
    if not logs:
        raise ValueError("请先运行 P2，左侧棋子悬空确认时停止并释放")
    log = logs[-1]
    rows = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
    if (not rows or rows[-1].get("torque_release_confirmed") is not True
            or rows[0].get("rig_identity") != book.identity
            or rows[-1].get("location") != "source_hover"):
        raise ValueError("需要本工位最近一次 P2 在取子悬空处停止并确认释放，棋子保持原位")
    samples = [r for r in rows if r.get("status")=="piece_located" and r.get("target_px")]
    if not samples or not any(r.get("status")=="piece_hover_check" for r in rows):
        raise ValueError("缺少 P2 取子确认帧")
    sample = samples[-1]
    pos = sample["post_check_pose"]
    if max(abs(a-b) for a,b in zip(pos[:5],book.piece_view_actual[:5],strict=True))>4:
        raise ValueError("P2 取景姿态偏差过大")
    pixel = sample["center_px"]
    if book.mapper.pixel_to_st(pixel)[0]>=.35:
        raise ValueError("P2 选中的棋子不在标定区左侧 35% 内")
    name = sample.get("frame_requested")
    if not name or Path(name).name!=name or not name.startswith(log.stem+"-") or not name.endswith("-piece.png"):
        raise ValueError("该次 P2 未保存取子定位图")
    frame = load_bgr_image(folder/name)
    if frame.shape[1::-1]!=book.resolution:
        raise ValueError("取子帧分辨率不匹配")
    return frame, pixel


def compute_canvas_transform(
    canvas_w: int,
    canvas_h: int,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, int, int]:
    """计算保持宽高比居中的画布缩放参数 (scale, ox, oy, img_w, img_h)。"""
    cw = max(1, int(canvas_w))
    ch = max(1, int(canvas_h))
    iw = max(1, int(img_w))
    ih = max(1, int(img_h))
    scale = min(cw / iw, ch / ih)
    disp_w = max(1, int(round(iw * scale)))
    disp_h = max(1, int(round(ih * scale)))
    ox = (cw - disp_w) / 2.0
    oy = (ch - disp_h) / 2.0
    return float(scale), float(ox), float(oy), iw, ih


def canvas_to_image_px(
    cx: float,
    cy: float,
    transform: tuple[float, float, float, int, int],
) -> tuple[float, float] | None:
    """将画布显示坐标反算为原始图像像素 (u, v)；落在黑边之外时返回 None。"""
    scale, ox, oy, img_w, img_h = transform
    if (
        isinstance(cx, bool)
        or isinstance(cy, bool)
        or not isinstance(cx, (int, float))
        or not isinstance(cy, (int, float))
        or not (math.isfinite(float(cx)) and math.isfinite(float(cy)))
        or scale <= 0.0
    ):
        return None
    u = (float(cx) - ox) / scale
    v = (float(cy) - oy) / scale
    if u < -0.5 or v < -0.5 or u > (img_w - 1) + 0.5 or v > (img_h - 1) + 0.5:
        return None
    u = min(max(u, 0.0), float(img_w - 1))
    v = min(max(v, 0.0), float(img_h - 1))
    return round(u, 2), round(v, 2)


def _strict_int_pose(raw, label: str) -> list[int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 6 or any(type(v) is not int for v in raw):
        raise ValueError(f"{label} 须为 6 个整数步数")
    return list(raw)


def image_to_canvas_px(
    u: float,
    v: float,
    transform: tuple[float, float, float, int, int],
) -> tuple[float, float]:
    scale, ox, oy, _, _ = transform
    return ox + float(u) * scale, oy + float(v) * scale


def _load_or_init_dict(rig_path: Path) -> dict:
    data, _ = read_config(rig_path)
    if not isinstance(data, dict):
        raise ValueError("已有视觉平面标定文件根节点必须为 JSON 对象")
    return dict(data)


def save_piece_color(rig_path, name, profile, resolution, ranges_path=DEFAULT_RANGES):
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    if tuple(data["resolution"]) != tuple(resolution):
        raise ValueError("色样分辨率与工位不符")
    data["piece_palette"] = {**data.get("piece_palette", {}), name: profile}
    book = parse_visual_plane(data, ranges, digest)
    _atomic_save_rig(rig_path, data)
    return book


def sample_piece_view(robot, view, book, ranges, digest):
    """Bracket a new wrist frame with two torque-off stationary samples."""
    if view is None:
        raise ValueError("未启用腕部相机")
    port, before, limits = sample_stable_pose(robot, ranges, digest)
    if port.upper() != book.port or tuple(map(tuple, limits)) != book.limits:
        raise ValueError("串口或内部限位与原标定不一致")
    frame = next(view._fresh(view.stop, 2.0), None)
    if frame is None:
        raise ValueError("未收到新的观察帧")
    frame = frame.copy()
    end_port, after, end_limits = sample_stable_pose(robot, ranges, digest)
    if (port != end_port or limits != end_limits
            or any(abs(a-b) > 1 for a, b in zip(before, after, strict=True))):
        raise ValueError("取景期间臂体或设备发生变化，请托稳后重新采集")
    return port, (before, frame), limits


def save_anchor_pixels(
    rig_path: Path,
    pixels_by_name: dict[str, tuple[float, float]],
    ranges_path: Path = DEFAULT_RANGES,
    *,
    resolution: tuple[int, int] | None = None,
    new_piece_view: list[int] | None = None,
) -> dict:
    """保存 5 个标定点（4 角 + 1 中心）像素坐标，并在落盘前通过凸四边形与中心范围校验。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    res = tuple(resolution) if resolution is not None else tuple(data.get("resolution", DEFAULT_RESOLUTION))
    if len(res) != 2:
        raise ValueError("resolution 无效")

    for name in ANCHOR_ORDER:
        if name not in pixels_by_name:
            raise ValueError(f"保存 5 点像素前必须点满全部 5 个点，缺少：{name}")
    norm_pixels = {k: (round(float(pixels_by_name[k][0]), 2), round(float(pixels_by_name[k][1]), 2)) for k in ANCHOR_ORDER}
    validate_workspace_pixels(norm_pixels, (int(res[0]), int(res[1])))

    old_res = tuple(data.get("resolution", DEFAULT_RESOLUTION))
    same_res = len(old_res) == 2 and int(old_res[0]) == int(res[0]) and int(old_res[1]) == int(res[1])
    old_anchors = dict(data.get("anchors") or {})
    if new_piece_view is not None:
        old_anchors = {}
    elif "piece_view" in data and (not same_res or any(
            old_anchors.get(k, {}).get("pixel") != list(norm_pixels[k]) for k in ANCHOR_ORDER)):
        raise ValueError("变更棋子标定点请使用「棋子重标」重新采观察位")
    new_anchors: dict[str, dict] = {}
    for name in ANCHOR_ORDER:
        px = [norm_pixels[name][0], norm_pixels[name][1]]
        prev = old_anchors.get(name) if isinstance(old_anchors.get(name), dict) else {}
        prev_px = prev.get("pixel")
        entry: dict = {"pixel": px}
        # 仅当分辨率一致且像素未移动时保留已有只读采样关节；分辨率变化或像素移动时一律清空
        if (
            same_res
            and isinstance(prev_px, list)
            and len(prev_px) == 2
            and abs(float(prev_px[0]) - px[0]) <= 0.5
            and abs(float(prev_px[1]) - px[1]) <= 0.5
        ):
            if prev.get("up") is not None:
                entry["up"] = list(prev["up"])
            if prev.get("down") is not None:
                entry["down"] = list(prev["down"])
        new_anchors[name] = entry

    updated = {**data, "resolution": [int(res[0]), int(res[1])], "anchors": new_anchors}
    if new_piece_view is not None:
        updated["piece_view"] = {"actual": list(new_piece_view), "resolution": updated["resolution"]}
        updated.pop("piece_grasp", None)
    if not same_res:
        updated.pop("piece_palette", None)
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_piece_grasp(
    rig_path: Path,
    *,
    ref_center_px: tuple[float, float] | list[float],
    robot_profile: dict,
    ref_piece_up: list[int] | tuple[int, ...],
    ref_piece_open: list[int] | tuple[int, ...],
    ref_piece_hold: list[int] | tuple[int, ...],
    human_profile: dict | None = None,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入一组通用实体棋子颜色与抓放参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    piece_entry: dict = {
        "ref_center_px": [round(float(ref_center_px[0]), 2), round(float(ref_center_px[1]), 2)],
        "robot_profile": dict(robot_profile),
        "ref_piece_up": _strict_int_pose(ref_piece_up, "piece_grasp.ref_piece_up"),
        "ref_piece_open": _strict_int_pose(ref_piece_open, "piece_grasp.ref_piece_open"),
        "ref_piece_hold": _strict_int_pose(ref_piece_hold, "piece_grasp.ref_piece_hold"),
    }
    if human_profile is not None:
        piece_entry["human_profile"] = dict(human_profile)
    updated = {**data, "piece_grasp": piece_entry}
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def upsert_anchor_pose(
    rig_path: Path,
    name: str,
    level: str,
    position: list[int] | tuple[int, ...],
    port: str,
    limits: list[list[int]],
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """增量写入单个锚点的悬空 up 或触纸 down 关节读数（先全表校验再原子写）。"""
    if name not in ANCHOR_ORDER:
        raise ValueError(f"不支持的锚点名称：{name}")
    if level not in ("up", "down"):
        raise ValueError(f"不支持的锚点高度层：{level}")

    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    wc = data.get("workcell")
    if not isinstance(wc, dict) or str(wc.get("port", "")).upper() != port.upper() or wc.get("internal_limits") != limits:
        raise ValueError("新采点的串口或内部限位与已有标定表不一致")

    raw_anchors = dict(data.get("anchors") or {})
    if name not in raw_anchors or not isinstance(raw_anchors[name], dict) or "pixel" not in raw_anchors[name]:
        raise ValueError(f"锚点 {name} 尚未记录像素坐标，请先点选 5 点像素")

    anchor_entry = dict(raw_anchors[name])
    anchor_entry[level] = _strict_int_pose(position, f"anchors.{name}.{level}")
    raw_anchors[name] = anchor_entry
    updated = {**data, "anchors": raw_anchors}
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_piece_grasp(
    rig_path: Path,
    *,
    ref_center_px: tuple[float, float] | list[float],
    robot_profile: dict,
    ref_piece_up: list[int] | tuple[int, ...],
    ref_piece_open: list[int] | tuple[int, ...],
    ref_piece_hold: list[int] | tuple[int, ...],
    human_profile: dict | None = None,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入一组通用实体棋子颜色与抓放参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    piece_entry: dict = {
        "ref_center_px": [round(float(ref_center_px[0]), 2), round(float(ref_center_px[1]), 2)],
        "robot_profile": dict(robot_profile),
        "ref_piece_up": _strict_int_pose(ref_piece_up, "piece_grasp.ref_piece_up"),
        "ref_piece_open": _strict_int_pose(ref_piece_open, "piece_grasp.ref_piece_open"),
        "ref_piece_hold": _strict_int_pose(ref_piece_hold, "piece_grasp.ref_piece_hold"),
    }
    if human_profile is not None:
        piece_entry["human_profile"] = dict(human_profile)
    updated = {**data, "piece_grasp": piece_entry}
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_pen_grasp(
    rig_path: Path,
    *,
    search_roi_xywh: tuple[int, int, int, int] | list[int],
    ref_center_px: tuple[float, float] | list[float],
    ref_axis_deg: float,
    ref_pen_up: list[int] | tuple[int, ...],
    ref_pen_open: list[int] | tuple[int, ...],
    ref_pen_hold: list[int] | tuple[int, ...],
    j5_steps_per_deg: float = 0.0,
    max_angle_deg: float = 25.0,
    max_j5_delta_steps: int = 70,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入一组抓笔参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    updated = {
        **data,
        "pen_grasp": {
            "search_roi_xywh": [int(v) for v in search_roi_xywh],
            "ref_center_px": [round(float(ref_center_px[0]), 2), round(float(ref_center_px[1]), 2)],
            "ref_axis_deg": round(float(ref_axis_deg), 2),
            "ref_pen_up": _strict_int_pose(ref_pen_up, "pen_grasp.ref_pen_up"),
            "ref_pen_open": _strict_int_pose(ref_pen_open, "pen_grasp.ref_pen_open"),
            "ref_pen_hold": _strict_int_pose(ref_pen_hold, "pen_grasp.ref_pen_hold"),
            "j5_steps_per_deg": float(j5_steps_per_deg),
            "max_angle_deg": float(max_angle_deg),
            "max_j5_delta_steps": int(max_j5_delta_steps),
        },
    }
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_piece_grasp(
    rig_path: Path,
    *,
    ref_center_px: tuple[float, float] | list[float],
    robot_profile: dict,
    ref_piece_up: list[int] | tuple[int, ...],
    ref_piece_open: list[int] | tuple[int, ...],
    ref_piece_hold: list[int] | tuple[int, ...],
    human_profile: dict | None = None,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入一组通用实体棋子颜色与抓放参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    piece_entry: dict = {
        "ref_center_px": [round(float(ref_center_px[0]), 2), round(float(ref_center_px[1]), 2)],
        "robot_profile": dict(robot_profile),
        "ref_piece_up": _strict_int_pose(ref_piece_up, "piece_grasp.ref_piece_up"),
        "ref_piece_open": _strict_int_pose(ref_piece_open, "piece_grasp.ref_piece_open"),
        "ref_piece_hold": _strict_int_pose(ref_piece_hold, "piece_grasp.ref_piece_hold"),
    }
    if human_profile is not None:
        piece_entry["human_profile"] = dict(human_profile)
    updated = {**data, "piece_grasp": piece_entry}
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_piano_ref(
    rig_path: Path,
    *,
    left_key: int,
    left_pixel: tuple[float, float] | list[float],
    left_up: list[int] | tuple[int, ...],
    left_down: list[int] | tuple[int, ...],
    right_key: int,
    right_pixel: tuple[float, float] | list[float],
    right_up: list[int] | tuple[int, ...],
    right_down: list[int] | tuple[int, ...],
    piano_view=None,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入左右两键琴高参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    updated = {
        **data,
        "piano_ref": {
            **({"view":_strict_int_pose(piano_view,"piano_ref.view")} if piano_view is not None else {}),
            "left": {
                "key": int(left_key),
                "pixel": [round(float(left_pixel[0]), 2), round(float(left_pixel[1]), 2)],
                "up": _strict_int_pose(left_up, "piano_ref.left.up"),
                "down": _strict_int_pose(left_down, "piano_ref.left.down"),
            },
            "right": {
                "key": int(right_key),
                "pixel": [round(float(right_pixel[0]), 2), round(float(right_pixel[1]), 2)],
                "up": _strict_int_pose(right_up, "piano_ref.right.up"),
                "down": _strict_int_pose(right_down, "piano_ref.right.down"),
            },
        },
    }
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def save_piece_grasp(
    rig_path: Path,
    *,
    ref_center_px: tuple[float, float] | list[float],
    robot_profile: dict,
    ref_piece_up: list[int] | tuple[int, ...],
    ref_piece_open: list[int] | tuple[int, ...],
    ref_piece_hold: list[int] | tuple[int, ...],
    human_profile: dict | None = None,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """校验并原子写入一组通用实体棋子颜色与抓放参考。"""
    ranges, digest = load_ranges(ranges_path)
    data = _load_or_init_dict(rig_path)
    piece_entry: dict = {
        "ref_center_px": [round(float(ref_center_px[0]), 2), round(float(ref_center_px[1]), 2)],
        "robot_profile": dict(robot_profile),
        "ref_piece_up": _strict_int_pose(ref_piece_up, "piece_grasp.ref_piece_up"),
        "ref_piece_open": _strict_int_pose(ref_piece_open, "piece_grasp.ref_piece_open"),
        "ref_piece_hold": _strict_int_pose(ref_piece_hold, "piece_grasp.ref_piece_hold"),
    }
    if human_profile is not None:
        piece_entry["human_profile"] = dict(human_profile)
    updated = {**data, "piece_grasp": piece_entry}
    parse_visual_plane(updated, ranges, digest)
    _atomic_save_rig(rig_path, updated)
    return updated


def _print_status(rig_path: Path, ranges_path: Path):
    book = load_visual_plane(rig_path, ranges_path)
    summary = plane_status_summary(book)
    print(f"视觉平面标定：{rig_path}  端口：{summary['port']}  分辨率：{summary['resolution']}")
    print(f"观察位 observe_pose：{summary['observe_pose']}")
    print(
        f"5 点锚点像素：{len(summary['anchor_pixels'])}/5 {summary['anchor_pixels']}  "
        f"完整关节：{len(summary['anchor_poses_complete'])}/5 {summary['anchor_poses_complete']}"
    )
    if summary["has_mapper"]:
        print(
            f"中心点非线性残差（步）：up={summary['center_residual_up']}  "
            f"down={summary['center_residual_down']}"
        )
    print("抓笔参考 pen_grasp：" + ("已标定" if summary["has_pen_grasp"] else "未标定"))
    print("语音色库  " + ("、".join(summary["piece_colors"]) or "暂无色样"))
    if summary.get("has_piece_grasp"):
        opp_txt = "含对方棋子档案" if summary.get("has_human_piece_profile") else "兼容人手绘 O / 异色棋子"
        print(f"棋子参考 piece_grasp：已标定（{opp_txt}）")
    else:
        print("棋子参考 piece_grasp：未标定")
    if summary["has_piano_ref"]:
        print(f"琴高参考 piano_ref：已标定（覆盖琴键 {summary['piano_span'][0]}–{summary['piano_span'][1]}）")
    else:
        print("琴高参考 piano_ref：未标定")
    for mode, info in summary["readiness"].items():
        if info["ready"]:
            print(f"  [就绪] {mode}")
        else:
            print(f"  [待补] {mode}: {'；'.join(info['gaps'])}")


def _synthetic_targets_in_quad(mapper: PlaneMapper) -> tuple[np.ndarray, dict, dict]:
    """在当前工作区内部生成合成棋盘 4x4 网格、笔检测与 8 键坐标，仅用于离线 --dry-run。"""
    inv = np.linalg.inv(mapper.homography)

    def st_to_px(s: float, t: float) -> list[float]:
        v = inv @ np.array([s, t, 1.0], dtype=np.float64)
        return [float(v[0] / v[2]), float(v[1] / v[2])]

    grid = np.zeros((4, 4, 2), dtype=np.float64)
    for r in range(4):
        for c in range(4):
            grid[r, c] = st_to_px(0.20 + 0.20 * c, 0.20 + 0.20 * r)
    pen_center = st_to_px(0.15, 0.50)
    pen_det = {
        "center_px": pen_center,
        "axis_deg": 0.0,
        "resolution": list(mapper.resolution),
    }
    keys_px = [st_to_px(0.12 + 0.10 * i, 0.85) for i in range(8)]
    piano_reading = {
        "resolution": list(mapper.resolution),
        "labels": list("1234567i"),
        "upright_px": keys_px,
    }
    return grid, pen_det, piano_reading


def _run_offline_dry_run(rig_path: Path, ranges_path: Path, mode: str):
    mode = normalize_plane_mode(mode)
    book = load_visual_plane(rig_path, ranges_path)
    if book.mapper is None:
        raise ValueError("5 点平面映射尚未完整标定，无法进行离线预演")
    grid, pen_det, piano_reading = _synthetic_targets_in_quad(book.mapper)
    piano_book = book
    if book.piano_ref and book.piano_ref.view:
        from dataclasses import replace
        ref = book.piano_ref
        piano_book = replace(book, observe_pose=(ref.view[0], *book.observe_pose[1:]), via={})
        piano_reading["upright_px"] = np.linspace(ref.left.pixel, ref.right.pixel, 8).tolist()
    print(f"离线动态预演通过：{mode}（端口 {book.port}）")
    print(f"  中心非线性残差 up={book.mapper.center_residual_up}, down={book.mapper.center_residual_down}")

    if mode.startswith("piece_"):
        from .plane_desk import PIECE_ARM_SPEED, PIECE_ARM_STEPS_PER_SEC, SLOW_GRIP_SPEED, plane_timing, piece_settings, p2_place_target
        from .piece_colors import apply_choice
        choice, trim = piece_settings(rig_path, mode)
        place_pct = trim.pop("place_up_left_pct", [0]*9)
        if trim:
            book = apply_choice(book, choice)
            label = "P3 对局选色" if mode == "piece_round" else f"P2 {choice.robot or '原标定色'}"
            print(f"  {label}，y {trim['pick_dy_px']:+d} px，下探缩短 {trim['shorten_pct']}%，闭爪速度 {SLOW_GRIP_SPEED}")

        def preview_piece(dst):
            plan = plan_dynamic_piece_move(book, book.mapper, piece_det, dst, smooth=True, **trim)
            route = "putback_same" if mode == "piece_pick" else "place"
            before = book.observe_pose
            ms = 0
            for step in (*plan["pickup"], *plan[route]):
                ms += plane_timing(before, step.position, piece_mode=True)[0]
                before = step.position
            return f"取{len(plan['pickup'])}/放{len(plan[route])}，{ms} ms"

        print(f"  臂体速度寄存器 {PIECE_ARM_SPEED}，按 {PIECE_ARM_STEPS_PER_SEC:g} 步/秒估时。"
              "以下为同步目标插补时长之和，不含入场、微调、等待及回读。")
        piece_det = {
            "center_px": pen_det["center_px"],
            "resolution": list(book.resolution),
        }
        if mode == "piece_pick":
            print(f"  动态取放棋子：{preview_piece(piece_det['center_px'])}")
        else:
            if mode == "piece_cell":
                cells = list(range(9))
            elif mode.startswith("piece_cell"):
                cells = [int(mode[10:]) - 1]
            else:
                cells = list(range(9))
            summary = []
            for idx in cells:
                dst_px = cell_center_from_grid(book, book.mapper, grid, idx, resolution=book.resolution)
                dst_px = p2_place_target(dst_px, grid, idx, place_pct[idx])
                if place_pct[idx]:
                    print(f"  P2 第 {idx+1} 格松爪点向本格左、上各偏约 {place_pct[idx]}%")
                summary.append(f"第{idx + 1}格({preview_piece(dst_px)})")
            print("  动态棋子落格：" + ", ".join(summary))
        if mode == "piece_round":
            final = {"marks": ("O","O","X","O","X","","X","",""),
                     "grid_px": grid, "resolution": book.resolution}
            cells, steps = plan_victory_sweep(book, final, book.observe_pose[5])
            print(f"  合成胜局空爪划线 {cells}，含回位共 {len(steps)} 个目标")
            if book.piano_ref is not None:
                keys = list(range(book.piano_ref.left.key, book.piano_ref.right.key + 1))
                key_summary = []
                for k in keys:
                    path = plan_dynamic_piano_key(piano_book, book.mapper, piano_reading, k)
                    key_summary.append(f"key{k}({len(path)}步)")
                print("  终局实机弹琴：" + ", ".join(key_summary))
            else:
                print("  终局弹琴：未标定 piano_ref，对局终局将自动回退电脑音频演奏")
        print("未打开串口、相机或舵机。")
        return

    if mode in ("pen", "cell", "round") or mode.startswith("cell"):
        pen_plan = plan_dynamic_pen(book, book.mapper, pen_det)
        print(f"  动态取笔：{len(pen_plan['pickup'])} 步，放笔：{len(pen_plan['putback'])} 步")
        if mode == "cell":
            cells = [4]
        elif mode.startswith("cell"):
            cells = [int(mode[4:]) - 1]
        elif mode == "round":
            cells = list(range(9))
        else:
            cells = []
        if cells:
            summary = []
            for idx in cells:
                path = plan_cell_dash(
                    book,
                    book.mapper,
                    grid,
                    idx,
                    pen_up_hold=pen_plan["pen_up_hold"],
                )
                summary.append(f"第{idx + 1}格({len(path)}步)")
            print("  动态短横：" + ", ".join(summary))

    if mode.startswith(("key", "piano_")) or mode == "round":
        if book.piano_ref is None:
            raise ValueError(f"模式 {mode} 缺少 piano_ref")
        if mode.startswith("key"):
            keys = [int(mode[3:])]
        else:
            keys = list(range(book.piano_ref.left.key, book.piano_ref.right.key + 1))
        key_summary = []
        for k in keys:
            path = plan_dynamic_piano_key(piano_book, book.mapper, piano_reading, k)
            key_summary.append(f"key{k}({len(path)}步)")
        print("  动态弹琴：" + ", ".join(key_summary))
    print("未打开串口、相机或舵机。")


class PlaneCalibratePanel:
    """嵌入 ChessDesk 右侧的 5 点只读视觉标定向导（绝不上扭矩、绝不写目标）。"""

    def __init__(self, host, desk, rig_path: Path, port: str, ranges_path: Path = DEFAULT_RANGES):
        self.host = host
        self.desk = desk
        self.rig_path = Path(rig_path)
        self.port = port.upper()
        self.ranges_path = Path(ranges_path)
        self.ranges, self.digest = load_ranges(self.ranges_path)

        if not self.rig_path.exists():
            data = init_visual_plane_from_observation(ranges_path=self.ranges_path)
            obs_port = str(data["workcell"]["port"]).upper()
            if obs_port != self.port:
                raise ValueError(
                    f"默认观察位快照绑定串口 {obs_port}，与指定的 {self.port} 不一致；请先在目标端口采集观察位或新建配置文件"
                )
            _atomic_save_rig(self.rig_path, data)
        self.book = load_visual_plane(self.rig_path, self.ranges_path)

        self.frozen_frame = None
        self.new_piece_view = None
        self.frozen_res = self.book.resolution
        self.interact_mode = "idle"  # idle | pick_5pts | select_pen_roi | select_piece_robot | select_piece_human
        self.picked_pixels: list[tuple[float, float]] = []
        self.roi_drag_start: tuple[float, float] | None = None
        self.piece_drag_roi: tuple[int, int, int, int] | None = None
        self.piece_robot_det: dict | None = (
            {
                "center_px": list(self.book.piece_grasp.ref_center_px),
                "profile": dict(self.book.piece_grasp.robot_profile),
            }
            if self.book.piece_grasp
            else None
        )
        self.piece_human_det: dict | None = (
            {
                "profile": dict(self.book.piece_grasp.human_profile),
            }
            if (self.book.piece_grasp and self.book.piece_grasp.human_profile)
            else None
        )
        self.piece_poses: dict[str, list[int]] = {}
        self.left_sample = None
        if self.book.piece_grasp:
            self.piece_poses = {
                "ref_piece_up": list(self.book.piece_grasp.ref_piece_up),
                "ref_piece_open": list(self.book.piece_grasp.ref_piece_open),
                "ref_piece_hold": list(self.book.piece_grasp.ref_piece_hold),
            }

        self.pen_roi_xywh: tuple[int, int, int, int] | None = (
            self.book.pen_grasp.search_roi_xywh if self.book.pen_grasp else None
        )
        self.pen_detected: dict | None = (
            {
                "center_px": list(self.book.pen_grasp.ref_center_px),
                "axis_deg": self.book.pen_grasp.ref_axis_deg,
            }
            if self.book.pen_grasp
            else None
        )
        self.pen_poses: dict[str, list[int]] = {}
        if self.book.pen_grasp:
            self.pen_poses = {
                "ref_pen_up": list(self.book.pen_grasp.ref_pen_up),
                "ref_pen_open": list(self.book.pen_grasp.ref_pen_open),
                "ref_pen_hold": list(self.book.pen_grasp.ref_pen_hold),
            }

        self.piano_detected: dict | None = None
        self.piano_poses: dict[str, dict[str, list[int]]] = {"left": {}, "right": {}}
        if self.book.piano_ref:
            self.piano_poses["left"] = {
                "up": list(self.book.piano_ref.left.up),
                "down": list(self.book.piano_ref.left.down),
            }
            self.piano_poses["right"] = {
                "up": list(self.book.piano_ref.right.up),
                "down": list(self.book.piano_ref.right.down),
            }

        self._sampling = False
        self._sample_queue: Queue = Queue()
        self._build_ui()
        self._refresh_summary()
        self.host.after(50, self._poll_worker)

    def _build_ui(self):
        wrap = ttk.Frame(self.host, padding=6)
        wrap.pack(fill="both", expand=True)

        ttk.Label(
            wrap,
            text=f"5 点只读视觉标定 ({self.port} · 不上扭矩)",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(anchor="w")

        self.status_var = tk.StringVar(value="棋子标定请点「棋子重标」，使用 1b 固定时保存的画面。")
        ttk.Label(wrap, textvariable=self.status_var, wraplength=350, foreground="#1E4B8F").pack(
            anchor="w", pady=(2, 6)
        )

        # 标题与读数提示固定，缩放或小窗口下也能到达最后一组采样按钮。
        header = wrap
        scroll = tk.Canvas(header, highlightthickness=0, width=1, height=1)
        bar = ttk.Scrollbar(header, orient="vertical", command=scroll.yview)
        scroll.configure(yscrollcommand=bar.set)
        ttk.Button(header, text="跳到④ 钢琴采集 ↓",
                   command=lambda: scroll.yview_moveto(1)).pack(fill="x")
        bar.pack(side="right", fill="y")
        scroll.pack(side="left", fill="both", expand=True)
        wrap = ttk.Frame(scroll)
        window = scroll.create_window(0, 0, anchor="nw", window=wrap)
        scroll.bind("<Configure>", lambda event: scroll.itemconfigure(window, width=event.width))
        wrap.bind("<Configure>", lambda _: scroll.configure(scrollregion=scroll.bbox("all")))

        # 步骤 1：冻结画面并点选 5 点像素
        s1 = ttk.LabelFrame(wrap, text="① 观察位冻结并点选 5 像素 (TL→TR→BR→BL→中心)", padding=5)
        s1.pack(fill="x", pady=3)
        row1 = ttk.Frame(s1)
        row1.pack(fill="x")
        self.btn_freeze = ttk.Button(row1, text="冻结观察帧", command=self.freeze_frame)
        self.btn_freeze.pack(side="left", padx=(0, 4))
        ttk.Button(row1, text="载入1b观察帧", command=self.load_latest_observation_frame).pack(side="left", padx=4)
        ttk.Button(row1, text="解除冻结", command=self.unfreeze_frame).pack(side="left", padx=4)
        row1b = ttk.Frame(s1)
        row1b.pack(fill="x", pady=(4, 0))
        ttk.Button(row1b, text="开始点 5 点", command=self.start_pick_5pts).pack(side="left", padx=(0, 4))
        ttk.Button(row1b, text="撤销一点", command=self.undo_pick_pt).pack(side="left", padx=4)
        ttk.Button(row1b, text="棋子重标", command=self.start_piece_reteach).pack(side="left", padx=4)
        self.pts_var = tk.StringVar(value="")
        ttk.Label(s1, textvariable=self.pts_var, wraplength=340).pack(anchor="w", pady=(4, 0))

        # 步骤 2：手扶持棋子/笔采 5 点悬空 / 轻触关节
        s2 = ttk.LabelFrame(wrap, text="② 手持棋子/笔只读采 5 点关节 (悬空 UP / 轻触 DOWN)", padding=5)
        s2.pack(fill="x", pady=3)
        row2 = ttk.Frame(s2)
        row2.pack(fill="x")
        self.anchor_var = tk.StringVar(value="tl")
        ttk.Combobox(
            row2,
            textvariable=self.anchor_var,
            values=list(ANCHOR_ORDER),
            state="readonly",
            width=8,
        ).pack(side="left", padx=(0, 6))
        ttk.Button(row2, text="只读采 UP", command=lambda: self._start_sample_anchor("up")).pack(
            side="left", padx=3
        )
        ttk.Button(row2, text="只读采 DOWN", command=lambda: self._start_sample_anchor("down")).pack(
            side="left", padx=3
        )
        self.res_var = tk.StringVar(value="")
        ttk.Label(s2, textvariable=self.res_var, wraplength=340).pack(anchor="w", pady=(4, 0))

        # 步骤 3：棋子参考（默认） / 抓笔参考（保留）
        s3_nb = ttk.Notebook(wrap)
        s3_nb.pack(fill="x", pady=3)

        tab_piece = ttk.Frame(s3_nb, padding=5)
        s3_nb.add(tab_piece, text="③ 棋子参考（推荐）")
        row3p_a = ttk.Frame(tab_piece)
        row3p_a.pack(fill="x")
        ttk.Button(row3p_a, text="框选己方棋子", command=lambda: self.start_piece_roi("robot")).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(row3p_a, text="框选对方棋子(可选)", command=lambda: self.start_piece_roi("human")).pack(
            side="left", padx=4
        )
        ttk.Button(row3p_a, text="清对方色", command=self.clear_human_piece).pack(side="left", padx=4)
        row3p_b = ttk.Frame(tab_piece)
        row3p_b.pack(fill="x", pady=(4, 0))
        ttk.Button(row3p_b, text="采 piece_up", command=lambda: self._start_sample_piece("ref_piece_up")).pack(
            side="left", padx=2
        )
        ttk.Button(row3p_b, text="采 piece_open", command=lambda: self._start_sample_piece("ref_piece_open")).pack(
            side="left", padx=2
        )
        ttk.Button(row3p_b, text="采 piece_hold", command=lambda: self._start_sample_piece("ref_piece_hold")).pack(
            side="left", padx=2
        )
        ttk.Button(row3p_b, text="保存棋子参考", command=self.commit_piece_grasp).pack(side="left", padx=4)
        self.piece_var = tk.StringVar(value="")
        ttk.Label(tab_piece, textvariable=self.piece_var, wraplength=340).pack(anchor="w", pady=(4, 0))
        left_box = ttk.LabelFrame(tab_piece,text="左侧独立取子（只读，棋子须保持原位）")
        left_box.pack(fill="x")
        for i,(label,fn) in enumerate((
            ("① 载入最近 P2 左子",self.load_left_pick),
            ("② 采左悬空",lambda: self.sample_left_pick("up")),
            ("③ 采左抓取高度",lambda: self.sample_left_pick("opened")),
            ("④ 保存左侧参考",self.save_left_pick))):
            left_box.columnconfigure(i%2,weight=1)
            ttk.Button(left_box,text=label,command=fn).grid(row=i//2,column=i%2,sticky="ew")

        colors = ttk.Frame(s3_nb, padding=6)
        s3_nb.add(colors, text="语音色库")
        self.color_name = tk.StringVar(value="蓝")
        ttk.Label(colors, text="每种颜色框选一颗，四周留白。重复采集会更新同名色样。", wraplength=330).pack(anchor="w")
        self.palette_text = tk.StringVar(value="已采集  " + ("、".join(self.book.piece_palette) or "暂无"))
        ttk.Label(colors, textvariable=self.palette_text).pack(anchor="w", pady=5)
        ttk.Combobox(colors, state="readonly", values=list(COLORS), textvariable=self.color_name,
                     width=6).pack(side="left")
        ttk.Button(colors, text="框选并保存色样", command=lambda: self.start_piece_roi("palette")).pack(side="left", padx=8)

        tab_pen = ttk.Frame(s3_nb, padding=5)
        s3_nb.add(tab_pen, text="③ 抓笔参考（原方案）")
        row3a = ttk.Frame(tab_pen)
        row3a.pack(fill="x")
        ttk.Button(row3a, text="框选笔搜索区", command=self.start_pen_roi).pack(side="left", padx=(0, 4))
        ttk.Button(row3a, text="识别参考笔", command=self.detect_pen_on_frozen).pack(side="left", padx=4)
        row3b = ttk.Frame(tab_pen)
        row3b.pack(fill="x", pady=(4, 0))
        ttk.Button(row3b, text="采 pen_up", command=lambda: self._start_sample_pen("ref_pen_up")).pack(
            side="left", padx=2
        )
        ttk.Button(row3b, text="采 pen_open", command=lambda: self._start_sample_pen("ref_pen_open")).pack(
            side="left", padx=2
        )
        ttk.Button(row3b, text="采 pen_hold", command=lambda: self._start_sample_pen("ref_pen_hold")).pack(
            side="left", padx=2
        )
        ttk.Button(row3b, text="保存抓笔参考", command=self.commit_pen_grasp).pack(side="left", padx=4)
        self.pen_var = tk.StringVar(value="")
        ttk.Label(tab_pen, textvariable=self.pen_var, wraplength=340).pack(anchor="w", pady=(4, 0))

        # 步骤 4：可选 2 键琴高参考
        s4 = ttk.LabelFrame(wrap, text="④ 可选 2 键琴高参考 (空爪)", padding=5)
        s4.pack(fill="x", pady=3)
        ttk.Button(s4,text="侧琴取景（只读，托稳后仅转 J1，须看全 8 键）",
                   command=self.capture_side_piano).pack(fill="x")
        row4a = ttk.Frame(s4)
        row4a.pack(fill="x")
        ttk.Button(row4a, text="识别 8 键", command=self.detect_piano_on_frozen).pack(side="left", padx=(0, 6))
        ttk.Label(row4a, text="左键:").pack(side="left")
        self.left_key_var = tk.IntVar(value=self.book.piano_ref.left.key if self.book.piano_ref else 1)
        ttk.Spinbox(row4a, from_=1, to=7, textvariable=self.left_key_var, width=3).pack(side="left", padx=2)
        ttk.Label(row4a, text="右键:").pack(side="left")
        self.right_key_var = tk.IntVar(value=self.book.piano_ref.right.key if self.book.piano_ref else 8)
        ttk.Spinbox(row4a, from_=2, to=8, textvariable=self.right_key_var, width=3).pack(side="left", padx=2)
        row4b = ttk.Frame(s4)
        row4b.pack(fill="x", pady=(4, 0))
        for i, (side, label) in enumerate((("left", "左"), ("right", "右"))):
            row4b.columnconfigure(i, weight=1)
            for j, (level, action) in enumerate((("up", "悬空 UP"), ("down", "按下 DOWN"))):
                ttk.Button(row4b, text=f"采集{label}键 · {action}", width=12,
                           command=lambda s=side, l=level: self._start_sample_piano(s, l)
                           ).grid(row=i, column=j, sticky="ew", padx=2, pady=2)
        ttk.Button(s4, text="保存琴参考", command=self.commit_piano_ref).pack(fill="x", pady=3)
        self.piano_var = tk.StringVar(value="")
        ttk.Label(s4, textvariable=self.piano_var, wraplength=340).pack(anchor="w", pady=(4, 0))

        def wheel(event):
            if wrap.winfo_height() > scroll.winfo_height():
                scroll.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

        def bind_wheel(widget):
            if not isinstance(widget, (ttk.Spinbox, ttk.Combobox)):
                widget.bind("<MouseWheel>", wheel)
            for child in widget.winfo_children():
                bind_wheel(child)

        bind_wheel(scroll)

    def _refresh_summary(self):
        self.book = load_visual_plane(self.rig_path, self.ranges_path)
        self.palette_text.set("已采集  " + ("、".join(self.book.piece_palette) or "暂无"))
        summary = plane_status_summary(self.book)
        pts_done = [k for k in ANCHOR_ORDER if k in self.book.anchors]
        pose_done = summary["anchor_poses_complete"]
        self.pts_var.set(f"已存像素 {len(pts_done)}/5 ({', '.join(pts_done)})")
        if summary["has_mapper"]:
            self.res_var.set(
                f"5 点完成！中心残差 up={summary['center_residual_up']} / down={summary['center_residual_down']}"
            )
        else:
            missing = []
            for k in ANCHOR_ORDER:
                a = self.book.anchors.get(k)
                if a is None:
                    missing.append(f"{k}(缺像素)")
                elif not a.has_poses:
                    miss_lvl = [lvl for lvl in ("up", "down") if getattr(a, lvl) is None]
                    missing.append(f"{k}(缺{'/'.join(miss_lvl)})")
            self.res_var.set(f"关节完成 {len(pose_done)}/5；待补：{'，'.join(missing)}")

        pen_parts = []
        if self.pen_roi_xywh:
            pen_parts.append(f"ROI={list(self.pen_roi_xywh)}")
        if self.pen_detected:
            pen_parts.append(f"笔心={self.pen_detected['center_px']}")
        pen_parts.append(f"姿态={len(self.pen_poses)}/3")
        pen_parts.append("已落盘" if self.book.pen_grasp else "未落盘")
        self.pen_var.set(" · ".join(pen_parts))

        piece_parts = []
        if self.piece_robot_det:
            prof = self.piece_robot_det["profile"]
            piece_parts.append(f"己方ΔE={prof['delta_paper']}")
        else:
            piece_parts.append("未采己方色")
        if self.piece_human_det:
            piece_parts.append("含对方色")
        else:
            piece_parts.append("兼容手绘O/异色")
        piece_parts.append(f"姿态={len(self.piece_poses)}/3")
        piece_parts.append("已落盘" if self.book.piece_grasp else "未落盘")
        if self.book.piece_grasp and self.book.piece_grasp.left:
            piece_parts.append("左侧已标定")
        self.piece_var.set(" · ".join(piece_parts))

        p_parts = [
            f"左{self.left_key_var.get()}:{'+'.join(sorted(self.piano_poses['left'])) or '空'}",
            f"右{self.right_key_var.get()}:{'+'.join(sorted(self.piano_poses['right'])) or '空'}",
            ("已保存侧琴位" if self.book.piano_ref.view else "已保存正面琴位") if self.book.piano_ref else "未落盘",
        ]
        self.piano_var.set(" · ".join(p_parts))

    def _grab_live_frame(self):
        view = self.desk.view
        if view is None:
            raise ValueError("未启用腕部相机")
        if hasattr(view, "snapshot"):
            frame = view.snapshot()
        else:
            with view.ready:
                frame = None if view.frame is None else view.frame.copy()
        if frame is None:
            raise ValueError("尚未收到相机画面，请等待画面稳定")
        return frame

    def start_piece_reteach(self):
        try:
            frame, pos = load_fixed_piece_frame(self.book)
        except (ValueError, OSError, RobotError) as err:
            self.status_var.set(str(err))
            return
        self.frozen_frame = frame
        self.frozen_res = tuple(reversed(frame.shape[:2]))
        self.new_piece_view = pos
        self.start_pick_5pts()
        self.status_var.set("已载入 1b 固定帧。点左上、右上、右下、左下、中心，点满后备份并重置旧示教。")
        self.desk.force_canvas_redraw()

    def freeze_frame(self):
        try:
            frame = self._grab_live_frame()
        except ValueError as err:
            self.status_var.set(str(err))
            return
        self.new_piece_view = None
        self.interact_mode = "idle"
        self.frozen_frame = frame
        h, w = frame.shape[:2]
        self.frozen_res = (int(w), int(h))
        self.status_var.set(f"已冻结观察帧 ({w}x{h})。可点选 5 点或框选笔区域。")
        self.desk.force_canvas_redraw()

    def load_latest_observation_frame(self):
        if self.rig_path == DEFAULT_PLANE_RIG_PATH and read_config(self.rig_path)[0].get("observe_request"):
            return self.start_piece_reteach()
        try:
            png_path = find_latest_observation_png()
            frame = load_bgr_image(png_path)
        except (ValueError, OSError) as err:
            self.status_var.set(str(err))
            return
        self.new_piece_view = None
        self.interact_mode = "idle"
        self.frozen_frame = frame
        h, w = frame.shape[:2]
        self.frozen_res = (int(w), int(h))
        self.status_var.set(f"已载入 1b 观察帧 {png_path.name} ({w}x{h})。可开始点 5 点或框选笔区域。")
        self.desk.force_canvas_redraw()

    def unfreeze_frame(self):
        self.new_piece_view = None
        self.frozen_frame = None
        self.interact_mode = "idle"
        self.status_var.set("已恢复实时相机画面。")
        self.desk.force_canvas_redraw()

    def start_pick_5pts(self):
        if self.frozen_frame is None:
            self.freeze_frame()
            if self.frozen_frame is None:
                return
        self.interact_mode = "pick_5pts"
        self.picked_pixels = []
        self.status_var.set(f"请依次在画面点击：{ANCHOR_LABELS[ANCHOR_ORDER[0]]}")
        self.desk.force_canvas_redraw()

    def undo_pick_pt(self):
        if self.interact_mode == "pick_5pts" and self.picked_pixels:
            self.picked_pixels.pop()
            next_name = ANCHOR_ORDER[len(self.picked_pixels)]
            self.status_var.set(f"已撤销，请点击：{ANCHOR_LABELS[next_name]}")
            self.desk.force_canvas_redraw()

    def start_pen_roi(self):
        if self.frozen_frame is None:
            self.freeze_frame()
            if self.frozen_frame is None:
                return
        self.interact_mode = "select_pen_roi"
        self.roi_drag_start = None
        self.status_var.set("请在左侧冻结帧上按住鼠标左键拖框选中笔搜索区域。")

    def start_piece_roi(self, role: str):
        if self.frozen_frame is None:
            self.freeze_frame()
            if self.frozen_frame is None:
                return
        self.interact_mode = f"select_piece_{role}"
        self.roi_drag_start = None
        self.piece_drag_roi = None
        who = "己方棋子" if role == "robot" else "对方棋子"
        if role == "palette":
            self.sample_name = self.color_name.get()
            who = self.sample_name + "色棋子"
        self.status_var.set(f"请在左侧冻结帧上按住鼠标左键拖框套住一颗「{who}」（四周留白纸边）。")

    def clear_human_piece(self):
        self.piece_human_det = None
        self.status_var.set("已清除对方棋子颜色档案（将兼容人手绘 O 或任意异色棋子）。")
        self._refresh_summary()
        self.desk.force_canvas_redraw()

    def on_canvas_press(self, cx: float, cy: float, transform):
        px = canvas_to_image_px(cx, cy, transform)
        if px is None:
            return
        if self.interact_mode == "pick_5pts":
            if len(self.picked_pixels) >= 5:
                return
            self.picked_pixels.append(px)
            if len(self.picked_pixels) < 5:
                next_name = ANCHOR_ORDER[len(self.picked_pixels)]
                self.status_var.set(f"已点 {len(self.picked_pixels)}/5，请点击：{ANCHOR_LABELS[next_name]}")
                self.desk.force_canvas_redraw()
                return
            # 点满 5 点，校验并原子保存
            pix_map = {k: p for k, p in zip(ANCHOR_ORDER, self.picked_pixels, strict=True)}
            try:
                save_anchor_pixels(
                    self.rig_path,
                    pix_map,
                    self.ranges_path,
                    resolution=self.frozen_res,
                    new_piece_view=self.new_piece_view,
                )
                if self.new_piece_view is not None:
                    self.new_piece_view = None
                    self.piece_poses.clear()
                    self.piece_robot_det = self.piece_human_det = None
                self.interact_mode = "idle"
                self.status_var.set("5 点像素已校验并保存，请按步骤 ② 采集 UP / DOWN。")
                self._refresh_summary()
            except (ValueError, OSError) as err:
                self.picked_pixels.clear()
                self.status_var.set(f"5 点像素校验未通过：{err}，请重新依次点击左上→右上→右下→左下→中心")
            self.desk.force_canvas_redraw()
            return

        if self.interact_mode in ("select_pen_roi", "select_piece_robot", "select_piece_human", "select_piece_palette"):
            self.roi_drag_start = px

    def on_canvas_drag(self, cx: float, cy: float, transform):
        if self.interact_mode not in ("select_pen_roi", "select_piece_robot", "select_piece_human", "select_piece_palette") or self.roi_drag_start is None:
            return
        px = canvas_to_image_px(cx, cy, transform)
        if px is None:
            return
        x0, y0 = self.roi_drag_start
        x1, y1 = px
        rx = int(round(min(x0, x1)))
        ry = int(round(min(y0, y1)))
        rw = int(round(abs(x1 - x0)))
        rh = int(round(abs(y1 - y0)))
        if rw >= 4 and rh >= 4:
            if self.interact_mode == "select_pen_roi":
                self.pen_roi_xywh = (rx, ry, rw, rh)
            else:
                self.piece_drag_roi = (rx, ry, rw, rh)
            self.desk.force_canvas_redraw()

    def on_canvas_release(self, cx: float, cy: float, transform):
        if self.interact_mode not in ("select_pen_roi", "select_piece_robot", "select_piece_human", "select_piece_palette") or self.roi_drag_start is None:
            return
        self.on_canvas_drag(cx, cy, transform)
        mode = self.interact_mode
        self.roi_drag_start = None
        self.interact_mode = "idle"
        if mode == "select_pen_roi":
            if not self.pen_roi_xywh or self.pen_roi_xywh[2] < 16 or self.pen_roi_xywh[3] < 16:
                self.status_var.set("笔搜索 ROI 过小（需 >= 16x16），请重画。")
            else:
                self.status_var.set(f"已选定笔搜索区 {list(self.pen_roi_xywh)}，请点击「识别参考笔」。")
                self._refresh_summary()
            self.desk.force_canvas_redraw()
            return

        roi = self.piece_drag_roi
        self.piece_drag_roi = None
        if not roi or roi[2] < 16 or roi[3] < 16:
            self.status_var.set("棋子框选区域过小（需 >= 16x16），请重画。")
            self.desk.force_canvas_redraw()
            return
        try:
            mask = _foreground(cv2.cvtColor(self.frozen_frame, cv2.COLOR_BGR2GRAY))
            det = sample_piece_profile(self.frozen_frame, roi, mask)
            if mode == "select_piece_palette":
                self.book = save_piece_color(self.rig_path, self.sample_name, det["profile"],
                                             self.frozen_res, self.ranges_path)
                self.status_var.set(f"{self.sample_name}色样本已保存，可继续采集其他颜色。")
            elif mode == "select_piece_robot":
                self.piece_robot_det = det
                self.status_var.set(
                    f"已提取己方棋子档案 中心={det['center_px']} ΔE={det['profile']['delta_paper']}。"
                    f"请只读采 piece_up / piece_open / piece_hold。"
                )
            else:
                self.piece_human_det = det
                self.status_var.set(
                    f"已提取对方棋子档案 中心={det['center_px']} ΔE={det['profile']['delta_paper']}。"
                )
            self._refresh_summary()
        except ValueError as err:
            self.status_var.set(f"棋子识别未通过：{err}")
        self.desk.force_canvas_redraw()

    def detect_pen_on_frozen(self):
        if self.frozen_frame is None:
            self.freeze_frame()
            if self.frozen_frame is None:
                return
        if self.pen_roi_xywh is None:
            self.status_var.set("请先点击「框选笔搜索区」。")
            return
        try:
            mask = _foreground(cv2.cvtColor(self.frozen_frame, cv2.COLOR_BGR2GRAY))
            det = locate_pen(self.frozen_frame, self.pen_roi_xywh, mask)
            self.pen_detected = det
            self.status_var.set(f"已识别笔心 {det['center_px']}，轴角 {det['axis_deg']}°。请继续只读采 3 个抓笔姿态。")
            self._refresh_summary()
            self.desk.force_canvas_redraw()
        except ValueError as err:
            self.status_var.set(f"笔识别失败：{err}")

    def capture_side_piano(self):
        ref = self.book.piece_view_actual
        if not ref:
            self.status_var.set("请先完成棋子观察位标定")
            return

        def done(port, sample, limits):
            from .toy_piano import locate
            pose,frame = sample
            if any(abs(a-b)>4 for a,b in zip(pose[1:],ref[1:],strict=True)) or abs(pose[0]-ref[0])<=4:
                raise ValueError(f"仅允许 J1 转向。请对照原观察位 J2–6 {list(ref[1:])}，当前 {list(pose[1:])}")
            if frame.shape[1::-1] != self.book.resolution:
                raise ValueError("侧琴图像分辨率不同")
            row = locate(frame)
            self.frozen_frame, self.frozen_res = frame, self.book.resolution
            self.interact_mode = "idle"
            self.piano_detected = dict(view=list(pose), upright_px=row.round(2).tolist(),
                                       resolution=list(self.book.resolution))
            self.left_key_var.set(1)
            self.right_key_var.set(8)
            self.piano_poses = {"left":{}, "right":{}}
            self._refresh_summary()
            self.status_var.set(f"已冻结侧琴位 J1={pose[0]}。请采集 1、8 键的 UP 和 DOWN，再保存琴参考。")
            self.desk.force_canvas_redraw()
        self.piano_detected = None
        self._run_read_only_sample("侧琴观察位",done,capture_view=True)

    def detect_piano_on_frozen(self):
        if self.piano_detected and "view" in self.piano_detected:
            self.status_var.set("已记录侧琴位，无需再次识别。改为正面琴请重开 P1。")
            return
        if self.frozen_frame is None:
            self.freeze_frame()
            if self.frozen_frame is None:
                return
        try:
            from .toy_piano import locate as locate_piano

            row = locate_piano(self.frozen_frame)
            h, w = self.frozen_frame.shape[:2]
            self.piano_detected = {
                "resolution": [int(w), int(h)],
                "upright_px": row.round(2).tolist(),
            }
            self.status_var.set("已在观察帧检出全部 8 个琴键！请选择左右键号并只读采样 UP / DOWN。")
            self.desk.force_canvas_redraw()
        except ValueError as err:
            self.status_var.set(f"8 键识别失败：{err}")

    def _run_read_only_sample(self, label: str, on_done, *, capture_view=False):
        if self._sampling:
            self.status_var.set("正在只读采样，请稍候…")
            return
        self._sampling = True
        self.status_var.set(f"正在只读采样 {label}（3 次静止读数，绝不上扭矩）…")

        def worker():
            try:
                robot = RealRobot(self.port)
                if capture_view:
                    port, pos, limits = sample_piece_view(
                        robot, self.desk.view, self.book, self.ranges, self.digest)
                else:
                    port, pos, limits = sample_stable_pose(robot, self.ranges, self.digest)
                self._sample_queue.put(("ok", (port, pos, limits, on_done)))
            except Exception as err:
                self._sample_queue.put(("err", str(err)))

        Thread(target=worker, daemon=True).start()

    def _poll_worker(self):
        try:
            while True:
                kind, payload = self._sample_queue.get_nowait()
                self._sampling = False
                if kind == "err":
                    self.status_var.set(f"采样未通过：{payload}")
                else:
                    port, pos, limits, cb = payload
                    try:
                        cb(port, pos, limits)
                    except (ValueError, OSError) as err:
                        self.status_var.set(f"校验失败：{err}")
        except Empty:
            pass
        if not self.desk.closing:
            self.host.after(50, self._poll_worker)

    def _start_sample_anchor(self, level: str):
        name = self.anchor_var.get()
        if name not in ANCHOR_ORDER:
            return

        def done(port, pos, limits):
            upsert_anchor_pose(self.rig_path, name, level, pos, port, limits, self.ranges_path)
            self.status_var.set(f"已只读保存 {name}.{level} = {pos}")
            self._refresh_summary()
            self.desk.force_canvas_redraw()

        self._run_read_only_sample(f"{name}.{level}", done)

    def _start_sample_pen(self, key: str):
        def done(port, pos, limits):
            self.pen_poses[key] = list(pos)
            self.status_var.set(f"已采样 {key} = {pos}（共 {len(self.pen_poses)}/3）")
            self._refresh_summary()

        self._run_read_only_sample(key, done)

    def load_left_pick(self):
        if self._sampling:
            return
        self.left_sample = None
        try:
            self._refresh_summary()
            frame, pixel = left_pick_frame(self.rig_path,self.book)
            self.frozen_frame, self.frozen_res = frame, self.book.resolution
            self.new_piece_view, self.interact_mode = None, "idle"
            self.left_sample = dict(pixel=pixel)
            self.left_frame, self.left_identity = frame, self.book.identity
            self.status_var.set("确认白圈棋子和纸都没移动。托稳已释放的臂，张爪对准棋子正上方，再采左悬空。")
            self.desk.force_canvas_redraw()
        except (ValueError,OSError,KeyError,TypeError) as err:
            self.status_var.set(f"无法载入左子：{err}")

    def sample_left_pick(self, key):
        if not self.left_sample or self.left_frame is not self.frozen_frame:
            self.status_var.set("请重新载入 P2 左子并核对棋子位置")
            return
        if key=="opened" and "up" not in self.left_sample:
            self.status_var.set("先采左悬空")
            return
        def done(port,pos,limits):
            if port.upper()!=self.book.port or tuple(map(tuple,limits))!=self.book.limits:
                raise ValueError("设备与原标定不同")
            jaw = self.book.piece_grasp.ref_piece_open[5]
            if abs(pos[5]-jaw)>12:
                raise ValueError(f"请保持张爪 J6 约 {jaw}，当前 {pos[5]}")
            if key=="up":
                self.left_sample.pop("opened",None)
            self.left_sample[key] = list(pos)
            self.status_var.set("已采左悬空。保持张爪，下降至棋子位于两爪之间，不压纸，采左抓取高度。"
                                if key=="up" else "两个高度已采集，核对后点保存左侧参考。")
        self._run_read_only_sample("左侧取子",done)

    def save_left_pick(self):
        if (self._sampling or not self.left_sample or self.frozen_frame is not self.left_frame
                or "opened" not in self.left_sample):
            self.status_var.set("请先载入 P2 左子并采齐两个高度")
            return
        try:
            data = _load_or_init_dict(self.rig_path)
            if parse_visual_plane(data,self.ranges,self.digest).identity != self.left_identity:
                raise ValueError("标定已变化，请重新采集")
            data["piece_grasp"]["left"] = self.left_sample
            parse_visual_plane(data,self.ranges,self.digest)
            _atomic_save_rig(self.rig_path,data)
            self.left_sample = None
            self._refresh_summary()
            self.status_var.set("左侧参考已保存，重开 P2 核对悬空位置。")
        except (ValueError,OSError) as err:
            self.status_var.set(f"左侧参考未保存：{err}")

    def _start_sample_piece(self, key: str):
        def done(port, pos, limits):
            self.piece_poses[key] = list(pos)
            self.status_var.set(f"已采样 {key} = {pos}（共 {len(self.piece_poses)}/3）")
            self._refresh_summary()

        self._run_read_only_sample(key, done)

    def commit_piece_grasp(self):
        if self.piece_robot_det is None:
            self.status_var.set("请先点击「框选己方棋子」并提取己方棋子颜色档案。")
            return
        if not all(k in self.piece_poses for k in ("ref_piece_up", "ref_piece_open", "ref_piece_hold")):
            self.status_var.set("请先只读采齐 piece_up、piece_open、piece_hold 三个姿态。")
            return
        try:
            save_piece_grasp(
                self.rig_path,
                ref_center_px=self.piece_robot_det["center_px"],
                robot_profile=self.piece_robot_det["profile"],
                ref_piece_up=self.piece_poses["ref_piece_up"],
                ref_piece_open=self.piece_poses["ref_piece_open"],
                ref_piece_hold=self.piece_poses["ref_piece_hold"],
                human_profile=self.piece_human_det["profile"] if self.piece_human_det else None,
                ranges_path=self.ranges_path,
            )
            self.status_var.set("棋子参考 piece_grasp 已校验并保存！")
            self._refresh_summary()
        except ValueError as err:
            self.status_var.set(f"棋子参考校验失败：{err}")

    def commit_pen_grasp(self):
        if self.pen_roi_xywh is None or self.pen_detected is None:
            self.status_var.set("请先框选笔搜索区并点击「识别参考笔」。")
            return
        if not all(k in self.pen_poses for k in ("ref_pen_up", "ref_pen_open", "ref_pen_hold")):
            self.status_var.set("请先只读采齐 pen_up、pen_open、pen_hold 三个姿态。")
            return
        try:
            save_pen_grasp(
                self.rig_path,
                search_roi_xywh=self.pen_roi_xywh,
                ref_center_px=self.pen_detected["center_px"],
                ref_axis_deg=self.pen_detected["axis_deg"],
                ref_pen_up=self.pen_poses["ref_pen_up"],
                ref_pen_open=self.pen_poses["ref_pen_open"],
                ref_pen_hold=self.pen_poses["ref_pen_hold"],
                ranges_path=self.ranges_path,
            )
            self.status_var.set("抓笔参考 pen_grasp 已校验并保存！")
            self._refresh_summary()
        except ValueError as err:
            self.status_var.set(f"抓笔参考校验失败：{err}")

    def _start_sample_piano(self, side: str, level: str):
        def done(port, pos, limits):
            if port.upper()!=self.book.port or tuple(map(tuple,limits))!=self.book.limits:
                raise ValueError("琴键采样设备与工位不一致")
            self.piano_poses[side][level] = list(pos)
            self.status_var.set(f"已采样琴参考 {side}.{level} = {pos}")
            self._refresh_summary()

        self._run_read_only_sample(f"piano.{side}.{level}", done)

    def commit_piano_ref(self):
        if self.piano_detected is None:
            self.status_var.set("请先在观察帧点击「识别 8 键」。")
            return
        lk = int(self.left_key_var.get())
        rk = int(self.right_key_var.get())
        if not (1 <= lk < rk <= 8):
            self.status_var.set("左键编号必须严格小于右键编号（1..8）。")
            return
        if not all(lvl in self.piano_poses["left"] for lvl in ("up", "down")) or not all(
            lvl in self.piano_poses["right"] for lvl in ("up", "down")
        ):
            self.status_var.set("请先采齐左键和右键的 UP / DOWN 共 4 个姿态。")
            return
        try:
            pts = self.piano_detected["upright_px"]
            save_piano_ref(
                self.rig_path,
                left_key=lk,
                left_pixel=pts[lk - 1],
                left_up=self.piano_poses["left"]["up"],
                left_down=self.piano_poses["left"]["down"],
                right_key=rk,
                right_pixel=pts[rk - 1],
                right_up=self.piano_poses["right"]["up"],
                right_down=self.piano_poses["right"]["down"],
                piano_view=self.piano_detected.get("view"),
                ranges_path=self.ranges_path,
            )
            self.status_var.set(f"琴高参考 piano_ref（键 {lk}–{rk}）已校验并保存！")
            self._refresh_summary()
        except ValueError as err:
            self.status_var.set(f"琴高参考校验失败：{err}")

    def draw_overlay(self, canvas: tk.Canvas, transform: tuple[float, float, float, int, int]):
        # 绘制点选中的 5 点或已保存的 5 点工作区四边形
        pts_to_draw: list[tuple[str, tuple[float, float]]] = []
        if self.interact_mode == "pick_5pts" and self.picked_pixels:
            pts_to_draw = [(ANCHOR_ORDER[i], p) for i, p in enumerate(self.picked_pixels)]
        else:
            pts_to_draw = [(k, self.book.anchors[k].pixel) for k in ANCHOR_ORDER if k in self.book.anchors]

        corner_canvas = []
        for k, p in pts_to_draw:
            cx, cy = image_to_canvas_px(p[0], p[1], transform)
            color = "#00E676" if k != "center" else "#FFD54F"
            canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill=color, outline="#102030", width=2)
            canvas.create_text(cx + 8, cy - 8, text=k.upper(), fill=color, anchor="sw", font=("Microsoft YaHei UI", 9, "bold"))
            if k in CORNER_ORDER:
                corner_canvas.append((cx, cy))
        if len(corner_canvas) == 4:
            flat = [coord for xy in corner_canvas for coord in xy]
            canvas.create_polygon(*flat, outline="#00E676", fill="", width=2)

        if self.pen_roi_xywh:
            rx, ry, rw, rh = self.pen_roi_xywh
            x0, y0 = image_to_canvas_px(rx, ry, transform)
            x1, y1 = image_to_canvas_px(rx + rw, ry + rh, transform)
            canvas.create_rectangle(x0, y0, x1, y1, outline="#40C4FF", width=2, dash=(4, 3))

        if self.piece_drag_roi:
            rx, ry, rw, rh = self.piece_drag_roi
            x0, y0 = image_to_canvas_px(rx, ry, transform)
            x1, y1 = image_to_canvas_px(rx + rw, ry + rh, transform)
            color = "#00E676" if self.interact_mode == "select_piece_robot" else "#40C4FF"
            canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, dash=(4, 3))

        if self.piece_robot_det and "center_px" in self.piece_robot_det:
            pcx, pcy = image_to_canvas_px(
                self.piece_robot_det["center_px"][0],
                self.piece_robot_det["center_px"][1],
                transform,
            )
            r_px = float(self.piece_robot_det["profile"].get("radius_px", 14.0)) * transform[0]
            r_px = max(6.0, min(60.0, r_px))
            canvas.create_oval(pcx - r_px, pcy - r_px, pcx + r_px, pcy + r_px, outline="#00E676", width=2)
            canvas.create_text(pcx, pcy - r_px - 6, text="己方棋子", fill="#00E676", font=("Microsoft YaHei UI", 8, "bold"))

        if self.piece_human_det and "center_px" in self.piece_human_det:
            hcx, hcy = image_to_canvas_px(
                self.piece_human_det["center_px"][0],
                self.piece_human_det["center_px"][1],
                transform,
            )
            r_px = float(self.piece_human_det["profile"].get("radius_px", 14.0)) * transform[0]
            r_px = max(6.0, min(60.0, r_px))
            canvas.create_oval(hcx - r_px, hcy - r_px, hcx + r_px, hcy + r_px, outline="#40C4FF", width=2)
            canvas.create_text(hcx, hcy - r_px - 6, text="对方棋子", fill="#40C4FF", font=("Microsoft YaHei UI", 8, "bold"))

        if self.pen_detected:
            pcx, pcy = image_to_canvas_px(self.pen_detected["center_px"][0], self.pen_detected["center_px"][1], transform)
            canvas.create_oval(pcx - 5, pcy - 5, pcx + 5, pcy + 5, fill="#FF5252", outline="#FFFFFF", width=1.5)

        if self.piano_detected:
            for idx, pt in enumerate(self.piano_detected["upright_px"], 1):
                kx, ky = image_to_canvas_px(pt[0], pt[1], transform)
                canvas.create_oval(kx - 4, ky - 4, kx + 4, ky + 4, fill="#FFB300", outline="#102030", width=1)
                canvas.create_text(kx, ky - 8, text=str(idx), fill="#FFB300", font=("Microsoft YaHei UI", 8, "bold"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS 观察位 5 点视觉平面只读标定工具（绝不驱动机械臂）", allow_abbrev=False)
    parser.add_argument("--rig", type=Path, default=DEFAULT_PLANE_RIG_PATH)
    parser.add_argument("--ranges", type=Path, default=DEFAULT_RANGES)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init", action="store_true", help="从已核对的 16:18 空爪观察位记录初始化 visual_plane.json")
    action.add_argument("--status", action="store_true", help="离线检查 5 点平面标定完备度与残差")
    action.add_argument("--dry-run", metavar="MODE", help="离线预演指定动态模式（pen/cell/cell5/piano_win/round 等）")
    parser.add_argument("--obs-file", type=Path, default=DEFAULT_OBSERVE_EVIDENCE)
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的标定文件")
    args = parser.parse_args(argv)

    try:
        if args.init:
            if args.rig.exists() and not args.overwrite:
                raise ValueError(f"{args.rig} 已存在，为保护现有标定未覆盖（如需重建请另指定 --rig 或加 --overwrite）")
            data = init_visual_plane_from_observation(args.obs_file, args.ranges)
            _atomic_save_rig(args.rig, data)
            print(f"已从 {args.obs_file.name} 初始化 {args.rig}，observe_pose = {data['observe_pose']}")
            _print_status(args.rig, args.ranges)
            return 0

        if args.status:
            _print_status(args.rig, args.ranges)
            return 0

        if args.dry_run:
            _run_offline_dry_run(args.rig, args.ranges, args.dry_run)
            return 0
    except (ValueError, OSError, KeyboardInterrupt) as err:
        print(f"操作中止：{err}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
