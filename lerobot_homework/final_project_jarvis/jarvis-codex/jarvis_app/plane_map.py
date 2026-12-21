"""观察位 5 点 2D 视觉平面定位求解器与动态安全路径编译器。

纯离线模块：绝不访问串口、相机或 GUI。
核心安全不变量：
1. 严禁外推：任何目标像素必须落在 4 角点构成的工作区凸四边形内部（[0, 1]^2），
   玩具琴仅允许在标定左右参考键之间插值。
2. 所有预测姿态与插值子步均经过 joint_ranges.json 软件安全带（J1–J5 保留 MARGIN=8）校验。
3. 严禁在改变夹爪 J6 开度的同时移动臂体 J1–J5（由 fixed_rig.interpolate_leg 强制执行）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
import re

import cv2
import numpy as np

from .fixed_rig import (
    ARM_JOINTS,
    DEFAULT_OBSERVE_EVIDENCE,
    DEFAULT_RANGES,
    ENDING_KEYS,
    MAX_SPAN_JAW,
    MIN_GRIP_DELTA,
    _check_pose_bounds,
    _extract_sample_joints,
    interpolate_leg,
)
from .fixed_round import SONGS
from .piece_vision import validate_piece_profile
from .piece_colors import validate_palette
from .preflight import JOINT_IDS, load_ranges, valid_bounds
from .stage.recipe import Point
from .stage.sheet import fingerprint
from .stage.teaching import GRIP_DRIFT, MARGIN
from .connect_k import DEFAULT, Rules
from .strict_json import read_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLANE_RIG_PATH = ROOT / "runtime/chess-rig/visual_plane.json"

ANCHOR_ORDER = ("tl", "tr", "br", "bl", "center")
CORNER_ORDER = ("tl", "tr", "br", "bl")
DEFAULT_RESOLUTION = (1280, 720)
# 覆盖 6 V 供电抬臂常见 14–18 步重力静差，且仍严格小于 FINAL_TOL(22) 与 CORRIDOR_TOL(28)
OBSERVE_TRIM_MAX_STEPS = 20
MAX_CENTER_RESIDUAL_STEPS = 80.0
MIN_QUAD_AREA_PX2 = 4000.0
MIN_QUAD_EDGE_PX = 40.0
MIN_QUAD_SIN = 0.20
CENTER_ST_MIN = 0.18
CENTER_ST_MAX = 0.82

PLANE_MODE_RE = re.compile(
    r"pen|cell|cell[1-9]|key[1-8]|piano_(?:win|lose|draw)|round|piece_pick|piece_cell|piece_cell[1-9]|piece_round"
)


@dataclass(frozen=True)
class PlaneAnchor:
    """工作区单个标定锚点（像素 + 可选只读采集的持笔悬空/触纸关节步数）。"""

    name: str
    pixel: tuple[float, float]
    up: tuple[int, ...] | None = None
    down: tuple[int, ...] | None = None

    @property
    def has_poses(self) -> bool:
        return self.up is not None and self.down is not None

    def to_dict(self) -> dict:
        out: dict = {"pixel": [round(float(self.pixel[0]), 2), round(float(self.pixel[1]), 2)]}
        if self.up is not None:
            out["up"] = list(self.up)
        if self.down is not None:
            out["down"] = list(self.down)
        return out


@dataclass(frozen=True)
class PenGraspCal:
    """一组笔座/工作区取笔高度与旋转标定参考。"""

    search_roi_xywh: tuple[int, int, int, int]
    ref_center_px: tuple[float, float]
    ref_axis_deg: float
    ref_pen_up: tuple[int, ...]
    ref_pen_open: tuple[int, ...]
    ref_pen_hold: tuple[int, ...]
    j5_steps_per_deg: float = 0.0
    max_angle_deg: float = 25.0
    max_j5_delta_steps: int = 70

    def to_dict(self) -> dict:
        return {
            "search_roi_xywh": list(self.search_roi_xywh),
            "ref_center_px": [round(float(self.ref_center_px[0]), 2), round(float(self.ref_center_px[1]), 2)],
            "ref_axis_deg": round(float(self.ref_axis_deg), 2),
            "ref_pen_up": list(self.ref_pen_up),
            "ref_pen_open": list(self.ref_pen_open),
            "ref_pen_hold": list(self.ref_pen_hold),
            "j5_steps_per_deg": float(self.j5_steps_per_deg),
            "max_angle_deg": float(self.max_angle_deg),
            "max_j5_delta_steps": int(self.max_j5_delta_steps),
        }


@dataclass(frozen=True)
class LeftPickup:
    pixel: tuple[float, float]
    up: tuple[int, ...]
    opened: tuple[int, ...]


@dataclass(frozen=True)
class PieceGraspRef:
    """一组通用实体棋子颜色档案与取放参考姿态。"""

    ref_center_px: tuple[float, float]
    robot_profile: dict
    ref_piece_up: tuple[int, ...]
    ref_piece_open: tuple[int, ...]
    ref_piece_hold: tuple[int, ...]
    human_profile: dict | None = None
    left: LeftPickup | None = None

    def to_dict(self) -> dict:
        out: dict = {
            "ref_center_px": [round(float(self.ref_center_px[0]), 2), round(float(self.ref_center_px[1]), 2)],
            "robot_profile": validate_piece_profile(self.robot_profile, "robot_profile"),
            "ref_piece_up": list(self.ref_piece_up),
            "ref_piece_open": list(self.ref_piece_open),
            "ref_piece_hold": list(self.ref_piece_hold),
        }
        if self.human_profile is not None:
            out["human_profile"] = validate_piece_profile(self.human_profile, "human_profile")
        if self.left:
            out["left"] = dict(pixel=list(self.left.pixel),up=list(self.left.up),opened=list(self.left.opened))
        return out


@dataclass(frozen=True)
class PianoKeyRef:
    """单个参考琴键的像素坐标与空爪悬空/按下姿态。"""

    key: int
    pixel: tuple[float, float]
    up: tuple[int, ...]
    down: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "key": int(self.key),
            "pixel": [round(float(self.pixel[0]), 2), round(float(self.pixel[1]), 2)],
            "up": list(self.up),
            "down": list(self.down),
        }


@dataclass(frozen=True)
class PianoPlaneRef:
    """左右两键琴高参考，用于内插中间各键。"""

    left: PianoKeyRef
    right: PianoKeyRef
    view: tuple[int, ...] | None = None

    def to_dict(self) -> dict:
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            **({"view":list(self.view)} if self.view is not None else {}),
        }


def _as_finite_xy(raw, label: str) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 2:
        raise ValueError(f"{label} 须为二维坐标 [u, v]")
    u, v = raw[0], raw[1]
    if isinstance(u, bool) or isinstance(v, bool) or not isinstance(u, (int, float, np.number)) or not isinstance(v, (int, float, np.number)):
        raise ValueError(f"{label} 坐标必须为数值")
    fu, fv = float(u), float(v)
    if not (math.isfinite(fu) and math.isfinite(fv)):
        raise ValueError(f"{label} 坐标不可为 NaN 或 Inf")
    return fu, fv


def _check_pixel_in_frame(px: tuple[float, float], resolution: tuple[int, int], label: str):
    w, h = resolution
    if not (0.0 <= px[0] <= float(w - 1) and 0.0 <= px[1] <= float(h - 1)):
        raise ValueError(f"{label} 像素 ({px[0]:.1f}, {px[1]:.1f}) 超出画面 [0,{w-1}]x[0,{h-1}]")


def _as_pose6(raw, label: str, ranges: dict[int, tuple[int, int]]) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 6 or any(type(v) is not int for v in raw):
        raise ValueError(f"{label} 须为 6 个整数步数")
    tup = tuple(raw)
    _check_pose_bounds(label, tup, ranges)
    return tup


def _st_from_homography(h_mat: np.ndarray, px: tuple[float, float], label: str) -> tuple[float, float]:
    u, v = _as_finite_xy(px, label)
    vec = h_mat @ np.array([u, v, 1.0], dtype=np.float64)
    w = float(vec[2])
    if w <= 1e-6:
        raise ValueError(f"workspace_out_of_bounds: {label} 投影分母无效")
    s = float(vec[0] / w)
    t = float(vec[1] / w)
    eps = 1e-6
    if not (-eps <= s <= 1.0 + eps and -eps <= t <= 1.0 + eps):
        raise ValueError(
            f"workspace_out_of_bounds: {label} ({u:.1f}, {v:.1f}) 落在 5 点标定工作区之外 (s={s:.3f}, t={t:.3f})"
        )
    return min(max(s, 0.0), 1.0), min(max(t, 0.0), 1.0)


def validate_workspace_pixels(
    pixels_by_name: dict[str, tuple[float, float]],
    resolution: tuple[int, int],
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """校验 4 角点顺时针凸四边形（及可选中心点在 [0.18, 0.82]^2 内），返回 (H, center_st)。"""
    norm_px: dict[str, tuple[float, float]] = {}
    for name in CORNER_ORDER:
        if name not in pixels_by_name:
            raise ValueError(f"缺少工作区角点：{name}")
        px = _as_finite_xy(pixels_by_name[name], f"anchors.{name}")
        _check_pixel_in_frame(px, resolution, f"anchors.{name}")
        norm_px[name] = px

    quad = np.array([norm_px[k] for k in CORNER_ORDER], dtype=np.float64)
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if float(lengths.min()) < MIN_QUAD_EDGE_PX:
        raise ValueError(f"工作区四边形边长过短（{lengths.min():.1f} px < {MIN_QUAD_EDGE_PX} px）")

    # 图像坐标系 x 向右、y 向下：顺时针凸四边形相邻边叉积严格为正
    next_edges = np.roll(edges, -1, axis=0)
    crosses = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.any(crosses <= 0.0):
        raise ValueError("工作区 4 角点必须按顺时针（左上→右上→右下→左下）构成严格凸四边形")

    sin_angles = crosses / (lengths * np.roll(lengths, -1))
    if float(sin_angles.min()) < MIN_QUAD_SIN:
        raise ValueError("工作区四边形存在过尖内角或近共线角点")

    area = 0.5 * abs(float(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - quad[:, 1] * np.roll(quad[:, 0], -1))))
    if area < MIN_QUAD_AREA_PX2:
        raise ValueError(f"工作区面积过小（{area:.1f} px² < {MIN_QUAD_AREA_PX2} px²）")

    dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    mat = cv2.getPerspectiveTransform(quad.astype(np.float32), dst.astype(np.float32))
    # 用 float64 DLT 再精确求解一次以消除 float32 舍入误差
    h_mat, _ = cv2.findHomography(quad, dst, method=0)
    if h_mat is None or not np.isfinite(h_mat).all():
        h_mat = mat.astype(np.float64)
    else:
        h_mat = h_mat.astype(np.float64)

    # 校验重投影误差
    proj = (h_mat @ np.column_stack((quad, np.ones(4, dtype=np.float64))).T).T
    if np.any(proj[:, 2] <= 1e-6):
        raise ValueError("工作区单应性矩阵奇异")
    reproj = proj[:, :2] / proj[:, 2:3]
    if float(np.max(np.abs(reproj - dst))) > 1e-4:
        raise ValueError("工作区单应性重投影误差异常")

    center_st = None
    if "center" in pixels_by_name:
        cpx = _as_finite_xy(pixels_by_name["center"], "anchors.center")
        _check_pixel_in_frame(cpx, resolution, "anchors.center")
        vec = h_mat @ np.array([cpx[0], cpx[1], 1.0], dtype=np.float64)
        if vec[2] <= 1e-6:
            raise ValueError("中心点投影分母无效")
        sc, tc = float(vec[0] / vec[2]), float(vec[1] / vec[2])
        eps = 1e-6
        if not (CENTER_ST_MIN - eps <= sc <= CENTER_ST_MAX + eps and CENTER_ST_MIN - eps <= tc <= CENTER_ST_MAX + eps):
            raise ValueError(
                f"中心标定点归一化位置 ({sc:.3f}, {tc:.3f}) 偏离工作区中心 [{CENTER_ST_MIN}, {CENTER_ST_MAX}]^2"
            )
        center_st = (min(max(sc, CENTER_ST_MIN), CENTER_ST_MAX), min(max(tc, CENTER_ST_MIN), CENTER_ST_MAX))

    return h_mat, center_st


class PlaneMapper:
    """5 点（4 角 + 1 中心）单应性 + 双线性二次气泡非线性关节映射器。"""

    def __init__(
        self,
        anchors: dict[str, PlaneAnchor],
        resolution: tuple[int, int],
        ranges: dict[int, tuple[int, int]],
    ):
        for name in ANCHOR_ORDER:
            if name not in anchors or not anchors[name].has_poses:
                raise ValueError(f"构建平面映射器缺少完整锚点：{name}")

        self.resolution = (int(resolution[0]), int(resolution[1]))
        self.ranges = dict(ranges)
        self.anchors = dict(anchors)

        pixels = {name: anchors[name].pixel for name in ANCHOR_ORDER}
        h_mat, center_st = validate_workspace_pixels(pixels, self.resolution)
        assert center_st is not None
        self.homography = h_mat
        self.center_st = center_st
        self.quad_px = np.array([pixels[k] for k in CORNER_ORDER], dtype=np.float64)

        sc, tc = center_st
        self._bubble_denom = sc * (1.0 - sc) * tc * (1.0 - tc)

        self._corner_up = np.array([anchors[k].up[:5] for k in CORNER_ORDER], dtype=np.float64)
        self._corner_down = np.array([anchors[k].down[:5] for k in CORNER_ORDER], dtype=np.float64)

        bilin_up_c = self._eval_bilin(self._corner_up, sc, tc)
        bilin_down_c = self._eval_bilin(self._corner_down, sc, tc)

        self._res_up = np.array(anchors["center"].up[:5], dtype=np.float64) - bilin_up_c
        self._res_down = np.array(anchors["center"].down[:5], dtype=np.float64) - bilin_down_c

        max_res_up = float(np.max(np.abs(self._res_up)))
        max_res_down = float(np.max(np.abs(self._res_down)))
        if max_res_up > MAX_CENTER_RESIDUAL_STEPS or max_res_down > MAX_CENTER_RESIDUAL_STEPS:
            raise ValueError(
                f"中心点非线性残差过大（up={max_res_up:.1f} 步, down={max_res_down:.1f} 步，"
                f"上限 {MAX_CENTER_RESIDUAL_STEPS:.0f} 步），请检查 4 角点顺时针顺序与 5 点采集姿态"
            )

    @property
    def center_residual_up(self) -> tuple[float, ...]:
        return tuple(round(float(x), 3) for x in self._res_up)

    @property
    def center_residual_down(self) -> tuple[float, ...]:
        return tuple(round(float(x), 3) for x in self._res_down)

    @staticmethod
    def _eval_bilin(corners_5: np.ndarray, s: float, t: float) -> np.ndarray:
        w = np.array(
            [(1.0 - s) * (1.0 - t), s * (1.0 - t), s * t, (1.0 - s) * t],
            dtype=np.float64,
        )
        return w @ corners_5

    def pixel_to_st(self, px: tuple[float, float] | list[float]) -> tuple[float, float]:
        """将图像像素映射到工作区归一化坐标 [0, 1]^2；严禁工作区外推。"""
        u, v = _as_finite_xy(px, "query_px")
        vec = self.homography @ np.array([u, v, 1.0], dtype=np.float64)
        w = float(vec[2])
        if w <= 1e-6:
            raise ValueError("workspace_out_of_bounds: 查询像素投影分母无效")
        s = float(vec[0] / w)
        t = float(vec[1] / w)
        eps = 1e-6
        if not (-eps <= s <= 1.0 + eps and -eps <= t <= 1.0 + eps):
            raise ValueError(
                f"workspace_out_of_bounds: 像素 ({u:.1f}, {v:.1f}) 落在 5 点标定工作区之外 (s={s:.3f}, t={t:.3f})"
            )
        return min(max(s, 0.0), 1.0), min(max(t, 0.0), 1.0)

    def contains_pixel(self, px: tuple[float, float] | list[float]) -> bool:
        try:
            self.pixel_to_st(px)
            return True
        except ValueError:
            return False

    def predict_raw_arm(self, px: tuple[float, float] | list[float], level: str) -> np.ndarray:
        """返回 J1–J5 浮点预测步数（5 个标定点均精确 0 误差）。"""
        if level not in ("up", "down"):
            raise ValueError(f"不支持的高度层：{level}")
        s, t = self.pixel_to_st(px)
        corners = self._corner_up if level == "up" else self._corner_down
        res = self._res_up if level == "up" else self._res_down
        bubble = (s * (1.0 - s) * t * (1.0 - t)) / self._bubble_denom
        return self._eval_bilin(corners, s, t) + res * bubble

    def predict_pose(
        self,
        px: tuple[float, float] | list[float],
        level: str,
        jaw: int,
        *,
        label: str = "predicted_pose",
    ) -> tuple[int, ...]:
        """预测 6 轴整数姿态并强制过软件安全带校验（J1–J5 保留 MARGIN=8）。"""
        raw = self.predict_raw_arm(px, level)
        pose = tuple(int(round(float(x))) for x in raw) + (int(jaw),)
        _check_pose_bounds(label, pose, self.ranges)
        return pose


@dataclass(frozen=True)
class VisualPlaneBook:
    """绑定单一串口、软件范围与内部限位的 5 点视觉平面标定表。"""

    port: str
    limits: tuple[tuple[int, int], ...]
    ranges: tuple[tuple[int, int], ...]
    digest: str
    observe_pose: tuple[int, ...]
    resolution: tuple[int, int]
    anchors: dict[str, PlaneAnchor]
    via: dict[str, tuple[tuple[int, ...], ...]]
    pen_grasp: PenGraspCal | None
    piano_ref: PianoPlaneRef | None
    mapper: PlaneMapper | None
    identity: str
    piece_grasp: PieceGraspRef | None = None
    piece_palette: dict = field(default_factory=dict)
    piece_view_actual: tuple[int, ...] | None = None

    @property
    def ranges_map(self) -> dict[int, tuple[int, int]]:
        return dict(zip(JOINT_IDS, self.ranges, strict=True))

    def at(self, name: str) -> tuple[int, ...]:
        if name == "board_view_empty":
            return self.observe_pose
        raise ValueError(f"视觉平面标定不包含固定点位：{name}")


def _parse_pen_grasp(
    raw,
    resolution: tuple[int, int],
    empty_jaw: int,
    ranges: dict[int, tuple[int, int]],
) -> PenGraspCal | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("pen_grasp 格式无效")
    roi = raw.get("search_roi_xywh")
    if (
        not isinstance(roi, (list, tuple))
        or len(roi) != 4
        or any(type(v) is not int for v in roi)
        or roi[2] < 16
        or roi[3] < 16
        or roi[0] < 0
        or roi[1] < 0
        or roi[0] + roi[2] > resolution[0]
        or roi[1] + roi[3] > resolution[1]
    ):
        raise ValueError("pen_grasp.search_roi_xywh 须落在画面内且尺寸 >= 16x16")
    center = _as_finite_xy(raw.get("ref_center_px"), "pen_grasp.ref_center_px")
    _check_pixel_in_frame(center, resolution, "pen_grasp.ref_center_px")
    axis = raw.get("ref_axis_deg")
    if isinstance(axis, bool) or not isinstance(axis, (int, float)) or not -90.0 <= float(axis) <= 90.0:
        raise ValueError("pen_grasp.ref_axis_deg 须在 [-90, 90] 内")

    p_up = _as_pose6(raw.get("ref_pen_up"), "pen_grasp.ref_pen_up", ranges)
    p_open = _as_pose6(raw.get("ref_pen_open"), "pen_grasp.ref_pen_open", ranges)
    p_hold = _as_pose6(raw.get("ref_pen_hold"), "pen_grasp.ref_pen_hold", ranges)

    if abs(p_up[5] - empty_jaw) > GRIP_DRIFT:
        raise ValueError(f"ref_pen_up 空爪 J6={p_up[5]} 与观察位 {empty_jaw} 偏差超过 {GRIP_DRIFT} 步")
    if abs(p_open[5] - empty_jaw) > GRIP_DRIFT:
        raise ValueError(f"ref_pen_open 空爪 J6={p_open[5]} 与观察位 {empty_jaw} 偏差超过 {GRIP_DRIFT} 步")
    if any(abs(a - b) > GRIP_DRIFT for a, b in zip(p_open[:5], p_hold[:5], strict=True)):
        raise ValueError("ref_pen_hold 与 ref_pen_open 的 J1–J5 偏移超过 2 步，请保持臂体静止仅闭合夹爪")
    jaw_delta = abs(p_hold[5] - p_open[5])
    if jaw_delta < MIN_GRIP_DELTA or jaw_delta > MAX_SPAN_JAW:
        raise ValueError(f"ref_pen_hold 夹爪变化 {jaw_delta} 步异常（需 {MIN_GRIP_DELTA}–{MAX_SPAN_JAW} 步）")

    j5_gain = raw.get("j5_steps_per_deg", 0.0)
    max_ang = raw.get("max_angle_deg", 25.0)
    max_j5 = raw.get("max_j5_delta_steps", 70)
    if (
        isinstance(j5_gain, bool)
        or not isinstance(j5_gain, (int, float))
        or not math.isfinite(float(j5_gain))
        or abs(float(j5_gain)) > 10.0
    ):
        raise ValueError("pen_grasp.j5_steps_per_deg 须在 [-10, 10] 内")
    if isinstance(max_ang, bool) or not isinstance(max_ang, (int, float)) or float(max_ang) <= 0.0:
        raise ValueError("pen_grasp.max_angle_deg 必须为正数")
    if type(max_j5) is not int or max_j5 < 0:
        raise ValueError("pen_grasp.max_j5_delta_steps 须为非负整数")

    return PenGraspCal(
        search_roi_xywh=(int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
        ref_center_px=center,
        ref_axis_deg=float(axis),
        ref_pen_up=p_up,
        ref_pen_open=p_open,
        ref_pen_hold=p_hold,
        j5_steps_per_deg=float(j5_gain),
        max_angle_deg=float(max_ang),
        max_j5_delta_steps=int(max_j5),
    )


def _parse_piece_grasp(
    raw,
    resolution: tuple[int, int],
    ranges: dict[int, tuple[int, int]],
) -> PieceGraspRef | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("piece_grasp 格式无效")
    center = _as_finite_xy(raw.get("ref_center_px"), "piece_grasp.ref_center_px")
    _check_pixel_in_frame(center, resolution, "piece_grasp.ref_center_px")
    robot_profile = validate_piece_profile(raw.get("robot_profile"), "piece_grasp.robot_profile")
    raw_human = raw.get("human_profile")
    human_profile = validate_piece_profile(raw_human, "piece_grasp.human_profile") if raw_human is not None else None

    p_up = _as_pose6(raw.get("ref_piece_up"), "piece_grasp.ref_piece_up", ranges)
    p_open = _as_pose6(raw.get("ref_piece_open"), "piece_grasp.ref_piece_open", ranges)
    p_hold = _as_pose6(raw.get("ref_piece_hold"), "piece_grasp.ref_piece_hold", ranges)

    if p_up[:5] == p_open[:5]:
        raise ValueError("ref_piece_up 与 ref_piece_open 的臂体位置重合，请区分悬空与贴近棋子高度")
    if abs(p_up[5] - p_open[5]) > GRIP_DRIFT:
        raise ValueError(f"ref_piece_up 与 ref_piece_open 张爪 J6 偏差超过 {GRIP_DRIFT} 步（{p_up[5]} vs {p_open[5]}）")
    if any(abs(a - b) > GRIP_DRIFT for a, b in zip(p_open[:5], p_hold[:5], strict=True)):
        raise ValueError("ref_piece_hold 与 ref_piece_open 的 J1–J5 偏移超过 2 步，请保持臂体静止仅闭合夹爪")
    jaw_delta = abs(p_hold[5] - p_open[5])
    if jaw_delta < 5 or jaw_delta > MAX_SPAN_JAW:
        raise ValueError(f"ref_piece_hold 夹爪变化 {jaw_delta} 步异常（需 5–{MAX_SPAN_JAW} 步）")

    left = None
    if "left" in raw:
        entry = raw["left"]
        if not isinstance(entry,dict):
            raise ValueError("左侧取子参考格式错误")
        left = LeftPickup(_as_finite_xy(entry.get("pixel"),"left.pixel"),
                          _as_pose6(entry.get("up"),"left.up",ranges),
                          _as_pose6(entry.get("opened"),"left.opened",ranges))
        for pose in (left.up,left.opened):
            if abs(p_open[5]-pose[5])>12:
                raise ValueError(f"请张爪至原取子开度 J6={p_open[5]} 附近，再采左侧参考")
        step = np.subtract(left.opened[:5],left.up[:5])
        normal = np.subtract(p_open[:5],p_up[:5])
        if np.dot(step,normal)<=0 or not .4 <= np.linalg.norm(step)/np.linalg.norm(normal) <= 1.6:
            raise ValueError("左侧悬空与抓取高度顺序或间距异常")
        if abs(step[0])>6 or max(abs(step[3:]))>6:
            raise ValueError("左侧下探偏转过大，请保持爪尖对准同一颗棋子")
    return PieceGraspRef(
        ref_center_px=center,
        robot_profile=robot_profile,
        ref_piece_up=p_up,
        ref_piece_open=p_open,
        ref_piece_hold=p_hold,
        human_profile=human_profile,
        left=left,
    )


def _parse_piano_ref(
    raw,
    resolution: tuple[int, int],
    empty_jaw: int,
    ranges: dict[int, tuple[int, int]],
) -> PianoPlaneRef | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("piano_ref 格式无效")

    def one(side: str) -> PianoKeyRef:
        item = raw.get(side)
        if not isinstance(item, dict):
            raise ValueError(f"piano_ref.{side} 缺失或格式无效")
        k = item.get("key")
        if type(k) is not int or not 1 <= k <= 8:
            raise ValueError(f"piano_ref.{side}.key 须为 1..8 整数")
        px = _as_finite_xy(item.get("pixel"), f"piano_ref.{side}.pixel")
        _check_pixel_in_frame(px, resolution, f"piano_ref.{side}.pixel")
        up = _as_pose6(item.get("up"), f"piano_ref.{side}.up", ranges)
        down = _as_pose6(item.get("down"), f"piano_ref.{side}.down", ranges)
        if abs(up[5] - empty_jaw) > GRIP_DRIFT or abs(down[5] - empty_jaw) > GRIP_DRIFT:
            raise ValueError(f"piano_ref.{side} 必须使用空爪开度（与观察位 J6={empty_jaw} 偏差 <= {GRIP_DRIFT}）")
        if up == down:
            raise ValueError(f"piano_ref.{side} 的悬空与按下姿态完全重合")
        return PianoKeyRef(key=k, pixel=px, up=up, down=down)

    left = one("left")
    right = one("right")
    if left.key >= right.key:
        raise ValueError(f"piano_ref 须满足 left.key < right.key（当前 {left.key} vs {right.key}）")
    if math.hypot(left.pixel[0] - right.pixel[0], left.pixel[1] - right.pixel[1]) < 20.0:
        raise ValueError("piano_ref 左右参考键像素重合或间距过近（< 20 px）")
    view = _as_pose6(raw["view"], "piano_ref.view", ranges) if "view" in raw else None
    return PianoPlaneRef(left=left, right=right, view=view)


def parse_visual_plane(data: dict, ranges: dict[int, tuple[int, int]], digest: str) -> VisualPlaneBook:
    if (
        not isinstance(data, dict)
        or data.get("kind") != "visual_plane_rig"
        or data.get("version") != 1
    ):
        raise ValueError("视觉平面标定文件格式无效（需要 kind=visual_plane_rig, version=1）")

    wc = data.get("workcell")
    if (
        not isinstance(wc, dict)
        or wc.get("software_ranges_sha256") != digest
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not isinstance(wc.get("port"), str)
        or not re.fullmatch(r"COM[1-9][0-9]*", wc["port"], re.IGNORECASE)
    ):
        raise ValueError("视觉平面标定与当前软件范围摘要或串口不匹配")
    raw_limits = wc.get("internal_limits")
    if (
        not isinstance(raw_limits, list)
        or len(raw_limits) != 6
        or any(not isinstance(pair, list) or len(pair) != 2 or not valid_bounds(pair) for pair in raw_limits)
    ):
        raise ValueError("视觉平面标定内部限位格式无效")
    for j, (lo, hi) in enumerate(raw_limits, 1):
        if not lo <= ranges[j][0] < ranges[j][1] <= hi:
            raise ValueError(f"J{j} 软件范围超出标定记录的舵机内部限位")

    observe_pose = _as_pose6(data.get("observe_pose"), "observe_pose", ranges)
    empty_jaw = observe_pose[5]

    raw_res = data.get("resolution", list(DEFAULT_RESOLUTION))
    if (
        not isinstance(raw_res, (list, tuple))
        or len(raw_res) != 2
        or any(type(v) is not int or v < 64 for v in raw_res)
    ):
        raise ValueError("resolution 须为 [width, height] 且 >= 64")
    resolution = (int(raw_res[0]), int(raw_res[1]))
    piece_view_actual = None
    if "piece_view" in data:
        view = data["piece_view"]
        if not isinstance(view, dict) or view.get("resolution") != list(resolution):
            raise ValueError("棋子观察帧分辨率与五点标定不一致")
        piece_view_actual = _as_pose6(view.get("actual"), "piece_view.actual", ranges)
        if any(abs(a-b) > OBSERVE_TRIM_MAX_STEPS
               for a, b in zip(piece_view_actual, observe_pose, strict=True)):
            raise ValueError("观察帧参考超出微调范围，请核对空爪观察位")

    raw_anchors = data.get("anchors") or {}
    if not isinstance(raw_anchors, dict):
        raise ValueError("anchors 须为对象")
    anchors: dict[str, PlaneAnchor] = {}
    held_jaws: list[tuple[str, int]] = []
    for name, item in raw_anchors.items():
        if name not in ANCHOR_ORDER:
            raise ValueError(f"不支持的锚点名称：{name}（仅支持 {ANCHOR_ORDER}）")
        if not isinstance(item, dict):
            raise ValueError(f"anchors.{name} 格式无效")
        px = _as_finite_xy(item.get("pixel"), f"anchors.{name}.pixel")
        _check_pixel_in_frame(px, resolution, f"anchors.{name}.pixel")
        up = _as_pose6(item["up"], f"anchors.{name}.up", ranges) if item.get("up") is not None else None
        down = _as_pose6(item["down"], f"anchors.{name}.down", ranges) if item.get("down") is not None else None
        if up is not None and down is not None and up == down:
            raise ValueError(f"anchors.{name} 的悬空 up 与触纸 down 姿态完全重合")
        if up is not None:
            held_jaws.append((f"anchors.{name}.up", up[5]))
        if down is not None:
            held_jaws.append((f"anchors.{name}.down", down[5]))
        anchors[name] = PlaneAnchor(name=name, pixel=px, up=up, down=down)

    # 若 4 个角点像素均已存在，即使还未采完关节也先验证凸四边形几何及参考点包含关系
    quad_h = None
    if all(k in anchors for k in CORNER_ORDER):
        pix_map = {k: anchors[k].pixel for k in ANCHOR_ORDER if k in anchors}
        quad_h, _ = validate_workspace_pixels(pix_map, resolution)

    pen_grasp = _parse_pen_grasp(data.get("pen_grasp"), resolution, empty_jaw, ranges)
    piece_grasp = _parse_piece_grasp(data.get("piece_grasp"), resolution, ranges)
    piano_ref = _parse_piano_ref(data.get("piano_ref"), resolution, empty_jaw, ranges)
    if piano_ref and piano_ref.view:
        if not piece_view_actual or not piece_grasp or (piano_ref.left.key,piano_ref.right.key)!=(1,8):
            raise ValueError("侧琴需要棋子观察位、棋子参考和第 1、8 键参考")
        if any(abs(a-b)>4 for a,b in zip(piano_ref.view[1:],piece_view_actual[1:],strict=True)):
            raise ValueError("侧琴观察位只允许转动 J1，J2–6 须保持棋盘观察姿态（±4 步）")
        if abs(piano_ref.view[0]-piece_view_actual[0]) <= 4:
            raise ValueError("侧琴观察位与原位重合，请改用正面识别")
        turned = (piano_ref.view[0], *observe_pose[1:])
        _check_pose_bounds("piano_view", turned, ranges)
        interpolate_leg("view_to_piano", observe_pose, turned, ranges)
    if quad_h is not None:
        if pen_grasp is not None:
            _st_from_homography(quad_h, pen_grasp.ref_center_px, "pen_grasp.ref_center_px")
        if piece_grasp is not None:
            _st_from_homography(quad_h, piece_grasp.ref_center_px, "piece_grasp.ref_center_px")
        if piano_ref is not None:
            _st_from_homography(quad_h, piano_ref.left.pixel, "piano_ref.left.pixel")
            _st_from_homography(quad_h, piano_ref.right.pixel, "piano_ref.right.pixel")

    # 校验持笔类锚点 J6 一致性
    if pen_grasp is not None:
        held_ref = pen_grasp.ref_pen_hold[5]
        for label, jaw in held_jaws:
            if abs(jaw - held_ref) > GRIP_DRIFT:
                raise ValueError(f"{label} 的持笔开度 J6={jaw} 与 ref_pen_hold ({held_ref}) 偏差超过 {GRIP_DRIFT} 步")
    elif held_jaws:
        base_label, base_jaw = held_jaws[0]
        for label, jaw in held_jaws[1:]:
            if abs(jaw - base_jaw) > GRIP_DRIFT:
                raise ValueError(f"{label} 的持笔开度 J6={jaw} 与 {base_label} ({base_jaw}) 偏差超过 {GRIP_DRIFT} 步")

    # 解析可选过渡点 via
    raw_via = data.get("via") or {}
    if not isinstance(raw_via, dict):
        raise ValueError("via 须为对象")
    via: dict[str, tuple[tuple[int, ...], ...]] = {}
    for key, pts in raw_via.items():
        if key not in ("to_pen", "to_board", "to_piano"):
            raise ValueError(f"不支持的过渡点分组 via.{key}")
        if not isinstance(pts, list):
            raise ValueError(f"via.{key} 须为列表")
        parsed_pts = []
        for idx, p in enumerate(pts, 1):
            pose = _as_pose6(p, f"via.{key}[{idx}]", ranges)
            if key in ("to_pen", "to_piano") and abs(pose[5] - empty_jaw) > GRIP_DRIFT:
                raise ValueError(f"via.{key}[{idx}] 必须为空爪 J6")
            if key == "to_board" and pen_grasp is not None and abs(pose[5] - pen_grasp.ref_pen_hold[5]) > GRIP_DRIFT:
                raise ValueError(f"via.to_board[{idx}] 必须为持笔 J6")
            parsed_pts.append(pose)
        via[key] = tuple(parsed_pts)

    mapper: PlaneMapper | None = None
    if all(k in anchors and anchors[k].has_poses for k in ANCHOR_ORDER):
        mapper = PlaneMapper(anchors, resolution, ranges)
        if pen_grasp is not None:
            mapper.pixel_to_st(pen_grasp.ref_center_px)
        if piece_grasp is not None:
            mapper.pixel_to_st(piece_grasp.ref_center_px)
            if piece_grasp.left:
                left = piece_grasp.left
                if mapper.pixel_to_st(left.pixel)[0] >= .35:
                    raise ValueError("左侧参考应位于工作区左侧 35% 内")
                for level,pose,base in (("up",left.up,piece_grasp.ref_piece_up),
                                        ("down",left.opened,piece_grasp.ref_piece_open)):
                    expected = (mapper.predict_raw_arm(left.pixel,level) + base[:5]
                                - mapper.predict_raw_arm(piece_grasp.ref_center_px,level))
                    if np.any(abs(expected-pose[:5]) > [32,35,35,12,12]):
                        raise ValueError("左侧示教与预估姿态相差过大，请核对图中位置与腕部角度")
        if piano_ref is not None:
            mapper.pixel_to_st(piano_ref.left.pixel)
            mapper.pixel_to_st(piano_ref.right.pixel)

    return VisualPlaneBook(
        port=wc["port"].upper(),
        limits=tuple((int(lo), int(hi)) for lo, hi in raw_limits),
        ranges=tuple(ranges[j] for j in JOINT_IDS),
        digest=digest,
        observe_pose=observe_pose,
        resolution=resolution,
        anchors=anchors,
        via=via,
        pen_grasp=pen_grasp,
        piano_ref=piano_ref,
        mapper=mapper,
        identity=fingerprint(data),
        piece_grasp=piece_grasp,
        piece_view_actual=piece_view_actual,
        piece_palette=validate_palette(data.get("piece_palette", {})),
    )


def load_visual_plane(
    rig_path: Path = DEFAULT_PLANE_RIG_PATH,
    ranges_path: Path = DEFAULT_RANGES,
) -> VisualPlaneBook:
    ranges, digest = load_ranges(ranges_path)
    data, _ = read_config(rig_path)
    return parse_visual_plane(data, ranges, digest)


def normalize_plane_mode(mode: str) -> str:
    if not isinstance(mode, str) or not PLANE_MODE_RE.fullmatch(mode):
        raise ValueError(
            f"不支持的视觉平面模式：{mode}（仅支持 pen、cell、cell1-9、key1-8、piano_win/lose/draw、round、piece_pick、piece_cell、piece_cell1-9、piece_round）"
        )
    return mode


def _chain(
    waypoints: list[tuple[str, tuple[int, ...]]],
    ranges: dict[int, tuple[int, int]],
    *,
    smooth: bool = False,
) -> tuple[Point, ...]:
    steps: list[Point] = []
    for (name_a, pos_a), (name_b, pos_b) in zip(waypoints, waypoints[1:], strict=False):
        leg = interpolate_leg(f"{name_a}_to_{name_b}", pos_a, pos_b, ranges)
        if smooth:
            if leg:
                steps.append(Point(f"{name_a}_to_{name_b}", pos_b))
        else:
            steps.extend(leg)
    return tuple(steps)


def _validate_cell_grid(grid_px, n=3) -> np.ndarray:
    try:
        grid = np.asarray(grid_px, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid_px 格式无效") from exc
    if grid.shape != (n+1, n+1, 2) or not np.isfinite(grid).all():
        raise ValueError(f"grid_px 须为 ({n+1}, {n+1}, 2) 有限坐标数组")
    for r in range(n):
        for c in range(n):
            quad = np.array([grid[r, c], grid[r, c + 1], grid[r + 1, c + 1], grid[r + 1, c]], dtype=np.float64)
            edges = np.roll(quad, -1, axis=0) - quad
            lengths = np.linalg.norm(edges, axis=1)
            if float(lengths.min()) < 12.0 or float(lengths.max()) > 6.0 * float(lengths.min()):
                raise ValueError("grid_px 存在退化或长宽比失真格")
            next_edges = np.roll(edges, -1, axis=0)
            crosses = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
            if np.any(crosses <= 0.0):
                raise ValueError("grid_px 网格非顺时针凸四边形（可能自交或倒置）")
            sin_angles = crosses / (lengths * np.roll(lengths, -1))
            if float(sin_angles.min()) < 0.15:
                raise ValueError("grid_px 存在过尖内角网格")
            area = 0.5 * abs(float(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - quad[:, 1] * np.roll(quad[:, 0], -1))))
            if area < 144.0:
                raise ValueError("grid_px 单元格面积过小")
    return grid


def cell_dash_pixels(
    grid_px,
    cell_idx: int,
    width_fraction: float = 0.25,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """根据识别出的 4x4 棋盘格交点，计算第 cell_idx (0..8) 格居中短横的左右端点像素。"""
    if type(cell_idx) is not int or not 0 <= cell_idx < 9:
        raise ValueError(f"格索引须为 0..8（当前 {cell_idx}）")
    if isinstance(width_fraction, bool) or not isinstance(width_fraction, (int, float)) or not 0.05 <= float(width_fraction) <= 0.60:
        raise ValueError("短横占比 width_fraction 须在 [0.05, 0.60] 内")
    grid = _validate_cell_grid(grid_px)
    row, col = divmod(cell_idx, 3)
    left_mid = 0.5 * (grid[row, col] + grid[row + 1, col])
    right_mid = 0.5 * (grid[row, col + 1] + grid[row + 1, col + 1])
    center = 0.5 * (left_mid + right_mid)
    half_vec = 0.5 * float(width_fraction) * (right_mid - left_mid)
    if float(np.linalg.norm(half_vec)) < 2.0:
        raise ValueError("棋盘格宽度过小，无法生成短横端点")
    a = center - half_vec
    b = center + half_vec
    return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))


def plan_cell_dash(
    book: VisualPlaneBook,
    mapper: PlaneMapper,
    grid_px,
    cell_idx: int,
    *,
    pen_up_hold: tuple[int, ...],
    width_fraction: float = 0.25,
    resolution: tuple[int, int] | list[int] | None = None,
    smooth: bool = False,
) -> tuple[Point, ...]:
    """动态规划从持笔待命位 -> 第 cell_idx 格短横 -> 回到持笔待命位的安全轨迹。"""
    if resolution is not None and tuple(resolution) != book.resolution:
        raise ValueError(f"棋盘图像分辨率 {tuple(resolution)} 与标定 {book.resolution} 不一致")
    if len(pen_up_hold) != 6 or any(type(v) is not int for v in pen_up_hold):
        raise ValueError("pen_up_hold 须为 6 整数步")
    held_jaw = pen_up_hold[5]
    ranges = book.ranges_map
    _check_pose_bounds("pen_up_hold", pen_up_hold, ranges)

    grid = _validate_cell_grid(grid_px)
    row, col = divmod(cell_idx, 3)
    for corner in (grid[row, col], grid[row, col + 1], grid[row + 1, col + 1], grid[row + 1, col]):
        mapper.pixel_to_st(corner)

    a_px, b_px = cell_dash_pixels(grid, cell_idx, width_fraction=width_fraction)
    tag = f"cell{cell_idx + 1}"
    a_up = mapper.predict_pose(a_px, "up", held_jaw, label=f"{tag}_a_up")
    a_down = mapper.predict_pose(a_px, "down", held_jaw, label=f"{tag}_a_down")
    b_down = mapper.predict_pose(b_px, "down", held_jaw, label=f"{tag}_b_down")
    b_up = mapper.predict_pose(b_px, "up", held_jaw, label=f"{tag}_b_up")

    if a_down == b_down:
        raise ValueError(f"第 {cell_idx + 1} 格短横起止落笔点完全重合")
    if a_up == a_down or b_up == b_down:
        raise ValueError(f"第 {cell_idx + 1} 格短横悬空与落笔点完全重合")

    via_board = [(f"to_board_{i}", p[:5] + (held_jaw,)) for i, p in enumerate(book.via.get("to_board", ()), 1)]
    return _chain(
        [
            ("pen_up_hold", pen_up_hold),
            *via_board,
            (f"{tag}_a_up", a_up),
            (f"{tag}_a_down", a_down),
            (f"{tag}_b_down", b_down),
            (f"{tag}_b_up", b_up),
            *reversed(via_board),
            ("pen_up_hold", pen_up_hold),
        ],
        ranges,
        smooth=smooth,
    )


def signed_axis_diff_deg(axis_deg: float, ref_axis_deg: float) -> float:
    """无向直杆轴角（周期 180°）的最小有符号角差，落在 [-90, 90)。"""
    diff = (float(axis_deg) - float(ref_axis_deg) + 90.0) % 180.0 - 90.0
    if diff == -0.0:
        diff = 0.0
    return diff


def plan_dynamic_pen(
    book: VisualPlaneBook,
    mapper: PlaneMapper,
    detected_pen: dict,
    *,
    empty_jaw: int | None = None,
    smooth: bool = False,
) -> dict:
    """根据相机实时检出的笔心与轴角，动态规划取笔与精确逆序放笔轨迹。"""
    if book.pen_grasp is None:
        raise ValueError("缺少抓笔参考 pen_grasp，请先在标定向导中完成抓笔参考标定")
    if not isinstance(detected_pen, dict) or "center_px" not in detected_pen or "axis_deg" not in detected_pen or "resolution" not in detected_pen:
        raise ValueError("笔检测结果缺少 center_px、axis_deg 或 resolution")
    if tuple(detected_pen["resolution"]) != book.resolution:
        raise ValueError(f"笔检测分辨率 {tuple(detected_pen['resolution'])} 与标定 {book.resolution} 不一致")

    pg = book.pen_grasp
    ranges = book.ranges_map
    if empty_jaw is None:
        jaw_open = book.observe_pose[5]
    else:
        if type(empty_jaw) is not int:
            raise ValueError("empty_jaw 须为整数步数")
        jaw_open = empty_jaw
    if abs(jaw_open - book.observe_pose[5]) > GRIP_DRIFT + 1:
        raise ValueError(f"当前空爪 J6={jaw_open} 与观察位 {book.observe_pose[5]} 偏差过大")
    jaw_hold = pg.ref_pen_hold[5]

    center_px = _as_finite_xy(detected_pen["center_px"], "detected_pen.center_px")
    raw_axis = detected_pen["axis_deg"]
    if isinstance(raw_axis, bool) or not isinstance(raw_axis, (int, float, np.number)) or not math.isfinite(float(raw_axis)):
        raise ValueError("detected_pen.axis_deg 无效")
    axis_deg = float(raw_axis)

    d_deg = signed_axis_diff_deg(axis_deg, pg.ref_axis_deg)
    if abs(d_deg) > pg.max_angle_deg:
        raise ValueError(f"笔杆偏角 {d_deg:.1f}° 超出允许范围 ±{pg.max_angle_deg:.1f}°")
    dj5 = int(round(d_deg * pg.j5_steps_per_deg))
    if abs(dj5) > pg.max_j5_delta_steps:
        raise ValueError(f"腕部旋转补偿 J5 偏移 {dj5} 步超出上限 ±{pg.max_j5_delta_steps} 步")

    # 相对 5 点持笔触纸平面提取参考抓笔高度/偏移，再叠加到实时笔心预测上
    delta_up = np.array(pg.ref_pen_up[:5], dtype=np.float64) - mapper.predict_raw_arm(pg.ref_center_px, "up")
    delta_open = np.array(pg.ref_pen_open[:5], dtype=np.float64) - mapper.predict_raw_arm(pg.ref_center_px, "down")

    raw_up = mapper.predict_raw_arm(center_px, "up") + delta_up
    raw_open = mapper.predict_raw_arm(center_px, "down") + delta_open
    raw_up[4] += dj5
    raw_open[4] += dj5

    dyn_up = tuple(int(round(float(x))) for x in raw_up) + (jaw_open,)
    dyn_open = tuple(int(round(float(x))) for x in raw_open) + (jaw_open,)
    dyn_hold = dyn_open[:5] + (jaw_hold,)
    dyn_up_hold = dyn_up[:5] + (jaw_hold,)

    _check_pose_bounds("dyn_pen_up", dyn_up, ranges)
    _check_pose_bounds("dyn_pen_open", dyn_open, ranges)
    _check_pose_bounds("dyn_pen_hold", dyn_hold, ranges)
    _check_pose_bounds("dyn_pen_up_hold", dyn_up_hold, ranges)

    obs = book.observe_pose[:5] + (jaw_open,)
    via_pen = [(f"to_pen_{i}", p[:5] + (jaw_open,)) for i, p in enumerate(book.via.get("to_pen", ()), 1)]

    pickup = _chain(
        [
            ("board_view_empty", obs),
            *via_pen,
            ("dyn_pen_up", dyn_up),
            ("dyn_pen_open", dyn_open),
            ("dyn_pen_hold", dyn_hold),
            ("dyn_pen_up_hold", dyn_up_hold),
        ],
        ranges,
        smooth=smooth,
    )
    putback = _chain(
        [
            ("dyn_pen_up_hold", dyn_up_hold),
            ("dyn_pen_hold", dyn_hold),
            ("dyn_pen_open", dyn_open),
            ("dyn_pen_up", dyn_up),
            *reversed(via_pen),
            ("board_view_empty", obs),
        ],
        ranges,
        smooth=smooth,
    )

    return {
        "pickup": pickup,
        "putback": putback,
        "pen_up_hold": dyn_up_hold,
        "dyn_up": dyn_up,
        "dyn_open": dyn_open,
        "dyn_hold": dyn_hold,
        "detected_center_px": [round(center_px[0], 2), round(center_px[1], 2)],
        "detected_axis_deg": round(axis_deg, 2),
        "angle_delta_deg": round(d_deg, 2),
        "j5_delta_steps": dj5,
    }


def plan_dynamic_piano_key(
    book: VisualPlaneBook,
    mapper: PlaneMapper,
    piano_reading: dict,
    key: int,
    *,
    empty_jaw: int | None = None,
    smooth: bool = False,
) -> tuple[Point, ...]:
    """根据相机检出的 8 键像素与左右 2 键高度参考，动态规划空爪单键按压与返回观察位路径。"""
    if book.piano_ref is None:
        raise ValueError("缺少琴高参考 piano_ref，请先标定左右两个参考键")
    if type(key) is not int or not 1 <= key <= 8:
        raise ValueError(f"琴键号须为 1..8 整数（当前 {key}）")
    pref = book.piano_ref
    if not (pref.left.key <= key <= pref.right.key):
        raise ValueError(
            f"目标琴键 {key} 超出已标定琴键内插区间 [{pref.left.key}, {pref.right.key}]，禁止琴键外推"
        )
    if not isinstance(piano_reading, dict) or "upright_px" not in piano_reading or "resolution" not in piano_reading:
        raise ValueError("piano_reading 缺少 upright_px 或 resolution")
    if tuple(piano_reading["resolution"]) != book.resolution:
        raise ValueError(f"琴图像分辨率 {tuple(piano_reading['resolution'])} 与标定 {book.resolution} 不一致")
    upright_px = piano_reading["upright_px"]
    if not isinstance(upright_px, (list, tuple)) or len(upright_px) != 8:
        raise ValueError("piano_reading.upright_px 须包含 8 个琴键坐标")

    target_px = _as_finite_xy(upright_px[key - 1], f"piano_key_{key}_px")
    ranges = book.ranges_map
    jaw_open = book.observe_pose[5] if empty_jaw is None else int(empty_jaw)

    delta_up_l = np.array(pref.left.up[:5], dtype=np.float64) - mapper.predict_raw_arm(pref.left.pixel, "up")
    delta_up_r = np.array(pref.right.up[:5], dtype=np.float64) - mapper.predict_raw_arm(pref.right.pixel, "up")
    delta_dn_l = np.array(pref.left.down[:5], dtype=np.float64) - mapper.predict_raw_arm(pref.left.pixel, "down")
    delta_dn_r = np.array(pref.right.down[:5], dtype=np.float64) - mapper.predict_raw_arm(pref.right.pixel, "down")

    alpha = float(key - pref.left.key) / float(pref.right.key - pref.left.key)
    delta_up = (1.0 - alpha) * delta_up_l + alpha * delta_up_r
    delta_dn = (1.0 - alpha) * delta_dn_l + alpha * delta_dn_r

    raw_up = mapper.predict_raw_arm(target_px, "up") + delta_up
    raw_dn = mapper.predict_raw_arm(target_px, "down") + delta_dn

    # Compensate the repeatable low-note bias along the measured keyboard.
    # Apply the same yaw to approach and press, without changing press depth.
    if book.piece_view_actual and book.piece_grasp and (pref.left.key, pref.right.key) == (1,8):
        pitch = (pref.right.down[0] - pref.left.down[0]) / 7
        correction = max(-2, min(2, round(.16 * pitch)))
        raw_up[0] += correction
        raw_dn[0] += correction

    key_up = tuple(int(round(float(x))) for x in raw_up) + (jaw_open,)
    key_dn = tuple(int(round(float(x))) for x in raw_dn) + (jaw_open,)
    _check_pose_bounds(f"dyn_key{key}_up", key_up, ranges)
    _check_pose_bounds(f"dyn_key{key}_down", key_dn, ranges)
    if key_up == key_dn:
        raise ValueError(f"动态计算的第 {key} 键悬空与按下姿态重合")

    obs = book.observe_pose[:5] + (jaw_open,)
    via_piano = [(f"to_piano_{i}", p[:5] + (jaw_open,)) for i, p in enumerate(book.via.get("to_piano", ()), 1)]
    return _chain(
        [
            ("board_view_empty", obs),
            *via_piano,
            (f"dyn_key{key}_up", key_up),
            (f"dyn_key{key}_down", key_dn),
            (f"dyn_key{key}_up", key_up),
            *reversed(via_piano),
            ("board_view_empty", obs),
        ],
        ranges,
        smooth=smooth,
    )


def cell_center_from_grid(
    book: VisualPlaneBook,
    mapper: PlaneMapper,
    grid_px,
    cell_idx: int,
    *,
    n: int = 3,
    resolution: tuple[int, int] | list[int] | None = None,
) -> tuple[float, float]:
    """校验目标格四角在工作区内，并返回格心像素。"""
    if type(cell_idx) is not int or not 0 <= cell_idx < n*n:
        raise ValueError(f"格索引须为 0..{n*n-1}（当前 {cell_idx}）")
    if resolution is not None and tuple(resolution) != book.resolution:
        raise ValueError(f"棋盘图像分辨率 {tuple(resolution)} 与标定 {book.resolution} 不一致")
    grid = _validate_cell_grid(grid_px,n)
    row, col = divmod(cell_idx, n)
    corners = (grid[row, col], grid[row, col + 1], grid[row + 1, col + 1], grid[row + 1, col])
    for corner in corners:
        mapper.pixel_to_st(corner)
    center = 0.25 * (corners[0] + corners[1] + corners[2] + corners[3])
    return float(center[0]), float(center[1])


def plan_victory_sweep(book, reading, empty_jaw: int, config: Rules = DEFAULT):
    """只沿棋子 UP 层掠过获胜的 K 个格心，保持空爪开度，往返走棋盘过渡点。"""
    from .chess_music import judge
    winner, line = judge(tuple(reading["marks"]), config)
    if winner != "X" or len(line) != config.k:
        raise ValueError("只有已确认的 JARVIS 胜局才能划线")
    pg, mapper = book.piece_grasp, book.mapper
    if not pg or not mapper:
        raise ValueError("胜利划线需要棋子悬空参考与五点标定")
    if type(empty_jaw) is not int or abs(empty_jaw - book.observe_pose[5]) > GRIP_DRIFT + 1:
        raise ValueError("空爪开度与观察位不一致")
    centers = [np.asarray(cell_center_from_grid(
        book, mapper, reading["grid_px"], i, n=config.n, resolution=reading["resolution"]
    )) for i in line]
    offset = np.asarray(pg.ref_piece_up[:5]) - mapper.predict_raw_arm(pg.ref_center_px, "up")
    obs = ("view", book.observe_pose[:5] + (empty_jaw,))
    via = [(f"board_via_{i}", p[:5] + (empty_jaw,)) for i, p in enumerate(book.via.get("to_board", ()))]
    route = [obs, *via]
    samples = [centers[0]]
    for start, end in zip(centers, centers[1:]):
        samples.extend(start + (end - start) * (k / 4) for k in range(1, 5))
    poses = []
    for i, px in enumerate(samples):
        raw = mapper.predict_raw_arm(tuple(px), "up") + offset
        pose = tuple(int(round(float(x))) for x in raw) + (empty_jaw,)
        poses.append(pose)
        route.append((f"win_{i}", pose))
    if len(set(poses[::4])) != config.k:
        raise ValueError("胜利线各格的悬空位置重合，请复核标定")
    end_pose = poses[-1]
    obs_pose = obs[1]
    if not via and abs(end_pose[1] - obs_pose[1]) >= 60:
        # 错峰抬升，底盘留到抬高后再转向观察位。
        win_lift_mid = (end_pose[0], (end_pose[1] + obs_pose[1]) // 2,
                        end_pose[2], obs_pose[3], obs_pose[4], empty_jaw)
        route.append(("win_lift_mid", win_lift_mid))
        if abs(end_pose[0] - obs_pose[0]) >= 10:
            win_lift_top = (end_pose[0], obs_pose[1], obs_pose[2],
                            obs_pose[3], obs_pose[4], empty_jaw)
            route.append(("win_lift_top", win_lift_top))
    route.extend([*reversed(via), obs])
    for label, pose in route:
        _check_pose_bounds(label, pose, book.ranges_map)
    return tuple(i + 1 for i in line), _chain(route, book.ranges_map, smooth=True)


def plan_dynamic_piece_move(
    book: VisualPlaneBook,
    mapper: PlaneMapper,
    detected_piece: dict,
    target_px: tuple[float, float] | list[float],
    *,
    empty_jaw: int | None = None,
    smooth: bool = False,
    pick_dy_px: int = 0,
    shorten_pct: int = 0,
    left_j1_trim: int = 0,
    left_hover_bias=None,
    left_pick_dx_px: int = 0,
    left_pick_dy_px: int = 0,
) -> dict:
    """根据相机检出的待抓棋子像素与目标落子像素，规划取子、落子与原地放回路径。"""
    if book.piece_grasp is None:
        raise ValueError("缺少棋子参考 piece_grasp，请先在标定向导中完成棋子参考标定")
    if not isinstance(detected_piece, dict) or "center_px" not in detected_piece or "resolution" not in detected_piece:
        raise ValueError("棋子检测结果缺少 center_px 或 resolution")
    if tuple(detected_piece["resolution"]) != book.resolution:
        raise ValueError(f"棋子图像分辨率 {tuple(detected_piece['resolution'])} 与标定 {book.resolution} 不一致")

    src_px = _as_finite_xy(detected_piece["center_px"], "detected_piece.center_px")
    dst_px = _as_finite_xy(target_px, "target_px")
    source_s, _ = mapper.pixel_to_st(src_px)
    mapper.pixel_to_st(dst_px)
    validate_pick_trim(pick_dy_px, shorten_pct, left_j1_trim, left_hover_bias, left_pick_dx_px, left_pick_dy_px)
    pick_px = (src_px[0], src_px[1] + pick_dy_px)
    mapper.pixel_to_st(pick_px)

    pg = book.piece_grasp
    ranges = book.ranges_map
    if empty_jaw is None:
        obs_jaw = book.observe_pose[5]
    else:
        if type(empty_jaw) is not int:
            raise ValueError("empty_jaw 须为整数步数")
        obs_jaw = empty_jaw
    if abs(obs_jaw - book.observe_pose[5]) > GRIP_DRIFT + 1:
        raise ValueError(f"当前空爪 J6={obs_jaw} 与观察位 {book.observe_pose[5]} 偏差过大")

    open_jaw = pg.ref_piece_open[5]
    hold_jaw = pg.ref_piece_hold[5]

    delta_up = np.array(pg.ref_piece_up[:5], dtype=np.float64) - mapper.predict_raw_arm(pg.ref_center_px, "up")
    delta_dn = np.array(pg.ref_piece_open[:5], dtype=np.float64) - mapper.predict_raw_arm(pg.ref_center_px, "down")

    up = mapper.predict_raw_arm(pick_px, "up") + delta_up
    down = mapper.predict_raw_arm(pick_px, "down") + delta_dn
    # Apply the local backlash correction before approaching, never at contact.
    # Fade to zero toward the centre of the calibrated workspace.
    source_trim = round(left_j1_trim * min(1., max(0., (.40-source_s)/.20)))
    up[0] += source_trim
    down[0] += source_trim
    # 沿原下探关节轨迹提前停止，百分比不是物理高度。闭爪和张爪共用该端点。
    down = down + (up - down) * (shorten_pct / 100)
    weight = 0.
    local_dx = local_dy = 0
    if pg.left and source_s < .40:
        # Local teaching replaces the global pickup offsets near the sample.
        s0,t0 = mapper.pixel_to_st(pg.left.pixel)
        _,t = mapper.pixel_to_st(src_px)
        weight = min(1., (.40-source_s)/(.40-s0), max(0.,(0.50-abs(t-t0))/.30))
        # P2 trial around the left sample only. Fade out before the far row.
        # Keep the measured centre unchanged for visual verification.
        scale = min(1.,max(0.,(.25-abs(t-t0))/.15))
        local_dx = round(left_pick_dx_px * scale)
        local_dy = round(left_pick_dy_px * scale)
        local_px = (src_px[0]+local_dx,src_px[1]+local_dy)
        mapper.pixel_to_st(local_px)
        def local(level,pose):
            return (mapper.predict_raw_arm(local_px,level) + pose[:5]
                    - mapper.predict_raw_arm(pg.left.pixel,level))
        up = (1-weight)*up + weight*local("up",pg.left.up)
        down = (1-weight)*down + weight*local("down",pg.left.opened)
    src_up_arm = tuple(int(round(float(x))) for x in up)
    src_dn_arm = tuple(int(round(float(x))) for x in down)
    dst_up_arm = tuple(int(round(float(x))) for x in (mapper.predict_raw_arm(dst_px, "up") + delta_up))
    # 目标格只使用 UP。关节中点不代表一半物理净空，张爪前不下探。

    # Unloaded approach only. Do not propagate servo bias to the descent
    # endpoint, loaded lift, putback, or placement.
    hover_reference = src_up_arm + (open_jaw,)
    bias = tuple(round(weight*b) for b in (left_hover_bias or [0]*5))
    src_up = tuple(a-b for a,b in zip(src_up_arm,bias,strict=True)) + (open_jaw,)
    src_open = src_dn_arm + (open_jaw,)
    src_hold = src_dn_arm + (hold_jaw,)
    src_up_hold = src_up_arm + (hold_jaw,)

    dst_up_hold = dst_up_arm + (hold_jaw,)
    dst_up_open = dst_up_arm + (open_jaw,)

    for lbl, pose in (
        ("piece_hover_reference", hover_reference),
        ("piece_src_up", src_up),
        ("piece_src_open", src_open),
        ("piece_src_hold", src_hold),
        ("piece_src_up_hold", src_up_hold),
        ("piece_dst_up_hold", dst_up_hold),
        ("piece_dst_up_open", dst_up_open),
    ):
        _check_pose_bounds(lbl, pose, ranges)

    if src_up == src_open or hover_reference == src_open:
        raise ValueError("动态计算取子悬空与张爪下探姿态重合")

    obs = book.observe_pose[:5] + (obs_jaw,)
    obs_open = book.observe_pose[:5] + (open_jaw,)
    via_pen = [(f"to_piece_{i}", p[:5] + (open_jaw,)) for i, p in enumerate(book.via.get("to_pen", ()), 1)]
    via_board_hold = [(f"to_board_{i}", p[:5] + (hold_jaw,)) for i, p in enumerate(book.via.get("to_board", ()), 1)]
    via_board_open = [(f"to_board_{i}", p[:5] + (open_jaw,)) for i, p in enumerate(book.via.get("to_board", ()), 1)]

    pickup_wps: list[tuple[str, tuple[int, ...]]] = [("board_view_empty", obs)]
    if obs_open != obs:
        pickup_wps.append(("obs_open_jaw", obs_open))
    pickup_wps.extend(via_pen)
    pickup_wps.extend(
        [
            ("piece_src_up", src_up),
            ("piece_src_open", src_open),
            ("piece_src_hold", src_hold),
            ("piece_src_up_hold", src_up_hold),
        ]
    )

    place_wps: list[tuple[str, tuple[int, ...]]] = [
        ("piece_src_up_hold", src_up_hold),
        *via_board_hold,
        ("piece_dst_up_hold", dst_up_hold),
        ("piece_dst_up_open", dst_up_open),
    ]
    ret_arm = obs_open if obs_open != obs else obs
    if smooth and not via_board_open and abs(dst_up_open[1] - ret_arm[1]) >= 60:
        # 先抬一半大臂并收回轻载手腕缩短力臂（保持 J3/J6 不动），削减回观察位起步电流尖峰
        lift_mid = (
            dst_up_open[0],
            (dst_up_open[1] + ret_arm[1]) // 2,
            dst_up_open[2],
            ret_arm[3],
            ret_arm[4],
            open_jaw,
        )
        _check_pose_bounds("piece_dst_lift_mid", lift_mid, ranges)
        place_wps.append(("piece_dst_lift_mid", lift_mid))
        if abs(dst_up_open[0] - ret_arm[0]) >= 10:
            # 先保持 J1 静止将 J2/J3 抬至观察高度，再单独转 J1 回观察位，避免三轴并发压降
            lift_top = (
                dst_up_open[0],
                ret_arm[1],
                ret_arm[2],
                ret_arm[3],
                ret_arm[4],
                open_jaw,
            )
            _check_pose_bounds("piece_dst_lift_top", lift_top, ranges)
            place_wps.append(("piece_dst_lift_top", lift_top))
    place_wps.extend(reversed(via_board_open))
    if obs_open != obs:
        place_wps.append(("obs_open_jaw", obs_open))
    place_wps.append(("board_view_empty", obs))

    putback_wps: list[tuple[str, tuple[int, ...]]] = [
        ("piece_src_up_hold", src_up_hold),
        ("piece_src_up", hover_reference),
        *reversed(via_pen),
    ]
    if obs_open != obs:
        putback_wps.append(("obs_open_jaw", obs_open))
    putback_wps.append(("board_view_empty", obs))

    return {
        "pickup": _chain(pickup_wps, ranges, smooth=smooth),
        "place": _chain(place_wps, ranges, smooth=smooth),
        "putback_same": _chain(putback_wps, ranges, smooth=smooth),
        "src_hover": src_up,
        "hover_reference": hover_reference,
        "hover_bias": bias,
        "dst_hover": dst_up_hold,
        "src_center_px": [round(src_px[0], 2), round(src_px[1], 2)],
        "pick_px": [round(x, 2) for x in pick_px],
        "source_j1_trim": round((1-weight)*source_trim),
        "left_weight": round(weight,3),
        "left_dx_applied_px": round(weight*local_dx,2),
        "left_dy_applied_px": round(weight*local_dy,2),
        "dst_center_px": [round(dst_px[0], 2), round(dst_px[1], 2)],
        "open_jaw": int(open_jaw),
        "hold_jaw": int(hold_jaw),
    }


def validate_pick_trim(pick_dy_px, shorten_pct, left_j1_trim=0, left_hover_bias=None, left_pick_dx_px=0, left_pick_dy_px=0):
    if type(left_pick_dy_px) is not int or abs(left_pick_dy_px)>20:
        raise ValueError("左侧取子纵向偏移须为 -20 到 20 的整数像素")
    if type(left_pick_dx_px) is not int or abs(left_pick_dx_px)>20:
        raise ValueError("左侧取子横向偏移须为 -20 到 20 的整数像素")
    if left_hover_bias is not None and (
        not isinstance(left_hover_bias,list) or len(left_hover_bias)!=5 or
        any(type(b) is not int or abs(b)>limit
            for b,limit in zip(left_hover_bias,(4,8,6,4,2),strict=True))
    ):
        raise ValueError("左侧悬空回读偏差须为 J1–5 的五个整数，绝对值上限为 4、8、6、4、2 步")
    if type(left_j1_trim) is not int or abs(left_j1_trim)>4:
        raise ValueError("左侧取子 J1 补偿须为 -4 到 4 的整数步")
    if type(pick_dy_px) is not int or not -20 <= pick_dy_px <= 20:
        raise ValueError("抓取纵向偏移须为 -20 到 20 的整数像素")
    if type(shorten_pct) is not int or not 0 <= shorten_pct <= 10:
        raise ValueError("下探缩短比例须为 0 到 10 的整数百分比")


def init_visual_plane_from_observation(
    obs_path: Path = DEFAULT_OBSERVE_EVIDENCE,
    ranges_path: Path = DEFAULT_RANGES,
    *,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
) -> dict:
    """从已核对空爪观察位只读记录初始化 visual_plane.json（绝不修改原记录）。"""
    ranges, digest = load_ranges(ranges_path)
    obs, _ = read_config(obs_path)
    if (
        not isinstance(obs, dict)
        or obs.get("name") != "board_view_empty"
        or obs.get("status") != "stable_read_only"
        or not isinstance(obs.get("samples"), list)
        or len(obs["samples"]) < 3
    ):
        raise ValueError("观察位记录不是有效的 stable_read_only 快照")
    port, positions, limits = _extract_sample_joints(obs["samples"][-1])
    for sample in obs["samples"][-3:]:
        s_port, s_pos, s_lim = _extract_sample_joints(sample)
        if s_pos != positions:
            raise ValueError("观察位末三次复读不一致")
        if s_port != port or s_lim != limits:
            raise ValueError("观察位末三次串口或内部限位不一致")
        s_digest = sample.get("software_ranges_sha256")
        if s_digest is not None and s_digest != digest:
            raise ValueError("观察位样本的软件范围摘要与当前配置不一致")
    data = {
        "kind": "visual_plane_rig",
        "version": 1,
        "workcell": {
            "port": port,
            "internal_limits": limits,
            "software_ranges_sha256": digest,
        },
        "observe_pose": positions,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "anchors": {},
        "via": {"to_pen": [], "to_board": [], "to_piano": []},
        "pen_grasp": None,
        "piece_grasp": None,
        "piano_ref": None,
    }
    parse_visual_plane(data, ranges, digest)
    return data


def plane_status_summary(book: VisualPlaneBook) -> dict:
    """汇总 5 点标定、抓笔参考、琴高参考及各动态模式完备度。"""
    anchor_pixels = [k for k in ANCHOR_ORDER if k in book.anchors]
    anchor_full = [k for k in ANCHOR_ORDER if k in book.anchors and book.anchors[k].has_poses]
    missing_anchors = [k for k in ANCHOR_ORDER if k not in anchor_full]

    has_mapper = book.mapper is not None
    has_pen = book.pen_grasp is not None
    has_piece = book.piece_grasp is not None
    has_human_piece = bool(book.piece_grasp and book.piece_grasp.human_profile is not None)
    has_piano = book.piano_ref is not None

    def piano_keys_covered(keys_needed) -> list[int]:
        if book.piano_ref is None:
            return list(keys_needed)
        lo, hi = book.piano_ref.left.key, book.piano_ref.right.key
        return [k for k in keys_needed if not (lo <= k <= hi)]

    readiness = {}
    for m in ("pen", "cell", "piano_win", "piano_lose", "piano_draw", "round", "piece_pick", "piece_cell", "piece_round"):
        gaps: list[str] = []
        if not has_mapper:
            gaps.append("缺 5 点平面锚点：" + ", ".join(missing_anchors))
        if m in ("pen", "cell", "round") and not has_pen:
            gaps.append("缺抓笔参考 pen_grasp")
        if m in ("piece_pick", "piece_cell", "piece_round") and not has_piece:
            gaps.append("缺棋子参考 piece_grasp")
        if m in ("piano_win", "piano_lose", "piano_draw", "round"):
            if not has_piano:
                gaps.append("缺琴高参考 piano_ref")
            else:
                rk = {"piano_win": "X", "piano_lose": "O", "piano_draw": "draw"}.get(m)
                needed = ENDING_KEYS if rk is None else sorted(set(SONGS[rk].keys))
                uncovered = piano_keys_covered(needed)
                if uncovered:
                    gaps.append(f"琴高参考未覆盖键 {uncovered}")
        readiness[m] = {"ready": len(gaps) == 0, "gaps": gaps}

    return {
        "port": book.port,
        "resolution": list(book.resolution),
        "observe_pose": list(book.observe_pose),
        "anchor_pixels": anchor_pixels,
        "anchor_poses_complete": anchor_full,
        "missing_anchors": missing_anchors,
        "has_mapper": has_mapper,
        "has_pen_grasp": has_pen,
        "has_piece_grasp": has_piece,
        "has_human_piece_profile": has_human_piece,
        "piece_colors": list(book.piece_palette),
        "has_piano_ref": has_piano,
        "piano_span": [book.piano_ref.left.key, book.piano_ref.right.key] if book.piano_ref else None,
        "center_residual_up": list(book.mapper.center_residual_up) if book.mapper else None,
        "center_residual_down": list(book.mapper.center_residual_down) if book.mapper else None,
        "readiness": readiness,
    }
