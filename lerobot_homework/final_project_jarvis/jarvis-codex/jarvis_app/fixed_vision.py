"""固定机位/空爪观察视角下的离线视觉模块。

提供两个无状态、无副作用的纯视觉接口：
- read_marks(frame, grid_px, blocked) -> tuple[str, ...]
  识别 3x3 棋盘九格中的空格 ""、闭合黑 "O"、以及居中近水平短横 "X"。
- locate_pen(frame, roi_xywh, blocked) -> dict
  在固定取笔区 ROI 内定位一支横放的粗黑笔，返回整幅图像素坐标下的中心、轴角和两端点。

约定：
- 输入 frame 为已转正（运行时已完成 180 度旋转）的原始 BGR uint8 图像，本模块不做旋转，也不修改输入数组。
- 不含任何判棋、策略、串口、相机或舵机控制逻辑。
- 仅依赖 NumPy 与 OpenCV。
"""

from __future__ import annotations

import math
import cv2
import numpy as np


_CELL_SIZE = 160
_CELL_MARGIN = 19  # 约 11.9% 格宽，裁去四周格线，保留中间 122x122 笔迹区


def _validate_frame_and_blocked(frame, blocked, *, grid_error: str) -> tuple[np.ndarray, np.ndarray]:
    """校验输入 BGR 图像与单通道遮挡掩膜，不修改原始数据。"""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(grid_error)
    h, w = frame.shape[:2]
    if h < 16 or w < 16:
        raise ValueError(grid_error)

    if not isinstance(blocked, np.ndarray):
        raise ValueError(grid_error)
    if blocked.ndim == 3 and blocked.shape[2] == 1:
        blk = blocked[:, :, 0]
    elif blocked.ndim == 2:
        blk = blocked
    else:
        raise ValueError(grid_error)
    if blk.shape != (h, w):
        raise ValueError(grid_error)

    blocked_u8 = (blk != 0).astype(np.uint8) * 255
    return frame, blocked_u8


def _validate_grid(grid_px, width: int, height: int, *, n=3) -> np.ndarray:
    """校验 (N+1)² 个网格交点的越界性、凸性、朝向与非退化性。"""
    try:
        grid = np.asarray(grid_px, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid") from exc

    if grid.shape != (n+1, n+1, 2) or not np.isfinite(grid).all():
        raise ValueError("grid")

    xs = grid[:, :, 0]
    ys = grid[:, :, 1]
    if np.any(np.diff(xs, axis=1) <= 0) or np.any(np.diff(ys, axis=0) <= 0):
        raise ValueError("grid")
    if xs.min() < 0.0 or xs.max() > float(width - 1) or ys.min() < 0.0 or ys.max() > float(height - 1):
        raise ValueError("grid")

    for i in range(n):
        for j in range(n):
            quad = np.array(
                [grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]],
                dtype=np.float64,
            )
            edges = np.roll(quad, -1, axis=0) - quad
            lengths = np.linalg.norm(edges, axis=1)
            if lengths.min() < 12.0 or lengths.max() > 6.0 * lengths.min():
                raise ValueError("grid")

            # 图像坐标系 x 向右、y 向下，顺时针凸四边形的相邻边叉积均严格为正
            next_edges = np.roll(edges, -1, axis=0)
            crosses = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
            if np.any(crosses <= 0.0):
                raise ValueError("grid")

            sin_angles = crosses / (lengths * np.roll(lengths, -1))
            if np.any(sin_angles < 0.15):
                raise ValueError("grid")

            # 有向面积（鞋带公式）
            area = 0.5 * abs(float(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - quad[:, 1] * np.roll(quad[:, 0], -1))))
            if area < 144.0:
                raise ValueError("grid")

    return grid.astype(np.float32)


def _normalize_axis_deg(angle_deg: float) -> float:
    """将角度归一化到 [-90, 90) 区间。"""
    angle = float(angle_deg)
    while angle >= 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    if angle == -0.0:
        angle = 0.0
    return angle


def _pca_axis(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """对二维点集 (N, 2) 做 PCA，返回 (质心, 单位主方向, 最大特征值, 最小特征值)。"""
    pts = pts_xy.astype(np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = (centered.T @ centered) / max(len(pts), 1)
    evals, evecs = np.linalg.eigh(cov)
    lam1 = float(max(evals[1], 0.0))
    lam2 = float(max(evals[0], 0.0))
    direction = evecs[:, 1]
    norm = float(np.linalg.norm(direction))
    if norm > 0.0:
        direction = direction / norm
    else:
        direction = np.array([1.0, 0.0], dtype=np.float64)
    return center, direction, lam1, lam2


def _extract_cell_ink(warped_bgr: np.ndarray) -> np.ndarray:
    """在透视校正后的 160x160 格子上提取中心笔迹区的二值墨迹掩膜。"""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)

    pad = 8
    lo = _CELL_MARGIN - pad
    hi = _CELL_SIZE - _CELL_MARGIN + pad
    ext = smooth[lo:hi, lo:hi]

    # 大核形态学闭运算 + 平滑，贴合局部渐变阴影和弱光纸面背景
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg_ext = cv2.morphologyEx(ext, cv2.MORPH_CLOSE, bg_kernel)
    bg_ext = cv2.GaussianBlur(bg_ext, (15, 15), 0)

    smooth_inner = smooth[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN].astype(np.float32)
    bg_inner = bg_ext[pad:-pad, pad:-pad].astype(np.float32)

    diff = bg_inner - smooth_inner
    rel = diff / np.maximum(bg_inner, 25.0)

    # 基于 MAD 估计当前格的背景噪声水平，兼顾浅色手绘线与弱光低对比度场景
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med)))
    sigma = 1.4826 * mad

    dark = (diff > max(9.0, 4.5 * sigma)) & (rel > 0.08)
    # 保护粗实心笔迹内部不被局部闭运算削弱
    paper_ref = float(np.percentile(bg_inner, 85))
    dark |= (smooth_inner < paper_ref * 0.55) & (diff > 6.0)

    dark_u8 = dark.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_u8, connectivity=8)

    cleaned = np.zeros_like(dark_u8)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= 6:
            cleaned[labels == idx] = 1
        elif area >= 4:
            peak = float(diff[labels == idx].max())
            if peak >= 20.0:
                cleaned[labels == idx] = 1
    return cleaned


def _classify_cell(warped_bgr: np.ndarray) -> str:
    """对单格透视校正图像分类，返回 '', 'O', 'X'，未知或多重笔迹抛 ValueError('ink')。"""
    inner = warped_bgr[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN]
    if np.median(cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)) < 35:
        raise ValueError("ink")
    ink = _extract_cell_ink(warped_bgr)
    inner_size = ink.shape[0]
    total_pixels = int(ink.sum())
    if total_pixels == 0:
        return ""

    ink_ratio = total_pixels / float(inner_size * inner_size)
    if ink_ratio > 0.55:
        raise ValueError("ink")

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    if not areas:
        return ""

    order = sorted(range(1, num_labels), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)
    main_idx = order[0]
    main_area = int(stats[main_idx, cv2.CC_STAT_AREA])

    # 存在第二个显著连通域（例如两条横、O 旁有墨点/额外笔迹）一律拒判
    if len(order) >= 2:
        second_area = int(stats[order[1], cv2.CC_STAT_AREA])
        if second_area >= 10 or second_area >= 0.08 * main_area:
            raise ValueError("ink")

    comp = (labels == main_idx).astype(np.uint8)
    bx = int(stats[main_idx, cv2.CC_STAT_LEFT])
    by = int(stats[main_idx, cv2.CC_STAT_TOP])
    bw = int(stats[main_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[main_idx, cv2.CC_STAT_HEIGHT])

    contours, hierarchy = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        raise ValueError("ink")

    hole_areas = sorted(
        (float(cv2.contourArea(c)) for c, h in zip(contours, hierarchy[0]) if h[3] >= 0),
        reverse=True,
    )

    # 1. 判定闭合 O：必须有且仅有一个显著内部孔洞，且尺寸与环状填充度合理
    if hole_areas and hole_areas[0] >= 120.0:
        if len(hole_areas) >= 2 and hole_areas[1] >= max(80.0, 0.25 * hole_areas[0]):
            raise ValueError("ink")
        bbox_area = float(bw * bh)
        aspect = bw / max(float(bh), 1.0)
        if (
            bw >= 0.20 * _CELL_SIZE
            and bh >= 0.20 * _CELL_SIZE
            and 0.45 <= aspect <= 2.2
            and hole_areas[0] / bbox_area >= 0.12
            and hole_areas[0] / float(main_area) >= 0.15
            and float(main_area) / bbox_area <= 0.85
        ):
            return "O"
        raise ValueError("ink")

    # 2. 判定居中近水平短横 X（目标长度为格宽 25%，禁止贴边、无大孔洞、直线且细长）
    if hole_areas and hole_areas[0] >= 25.0:
        raise ValueError("ink")

    if bx <= 2 or by <= 2 or (bx + bw) >= (inner_size - 2) or (by + bh) >= (inner_size - 2):
        raise ValueError("ink")

    ys, xs = np.nonzero(comp)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    length = float(max(rw, rh))
    thickness = float(min(rw, rh))
    if length < 0.15 * _CELL_SIZE or length > 0.45 * _CELL_SIZE:
        raise ValueError("ink")
    if thickness > 0.14 * _CELL_SIZE:
        raise ValueError("ink")
    if length / max(thickness, 1.0) < 2.3:
        raise ValueError("ink")

    fill_ratio = float(main_area) / max(length * max(thickness, 1.0), 1.0)
    if fill_ratio < 0.55:
        raise ValueError("ink")

    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0.0 or (float(main_area) / hull_area) < 0.72:
        raise ValueError("ink")

    center_inner, direction, lam1, lam2 = _pca_axis(pts)
    if lam1 / max(lam2, 1e-6) < 9.0:
        raise ValueError("ink")

    angle_deg = _normalize_axis_deg(math.degrees(math.atan2(direction[1], direction[0])))
    if abs(angle_deg) > 22.0:
        raise ValueError("ink")

    cx_cell = float(center_inner[0]) + _CELL_MARGIN
    cy_cell = float(center_inner[1]) + _CELL_MARGIN
    half = _CELL_SIZE * 0.5
    if abs(cx_cell - half) > 0.18 * _CELL_SIZE or abs(cy_cell - half) > 0.18 * _CELL_SIZE:
        raise ValueError("ink")

    return "X"


def read_marks(frame, grid_px, blocked) -> tuple[str, ...]:
    """读取 3x3 棋盘九格标记，返回长度 9 的元组（左上到右下 0..8）。

    错误码（ValueError）：
    - "grid"     : 图像/掩膜格式非法或 4x4x2 网格越界、退化、自交、倒置
    - "occluded" : 遮挡掩膜进入任一格笔迹区
    - "ink"      : 未知笔迹、断环、墨点、多重笔迹、非居中短横等
    """
    frame_bgr, blocked_u8 = _validate_frame_and_blocked(frame, blocked, grid_error="grid")
    h, w = frame_bgr.shape[:2]
    grid = _validate_grid(grid_px, w, h)

    dst = np.float32(
        [
            [0.0, 0.0],
            [float(_CELL_SIZE - 1), 0.0],
            [float(_CELL_SIZE - 1), float(_CELL_SIZE - 1)],
            [0.0, float(_CELL_SIZE - 1)],
        ]
    )

    warped_cells: list[np.ndarray] = []
    # 先统一完成九格透视校正与遮挡检查，保证遮挡优先于单格墨迹判错
    for i in range(3):
        for j in range(3):
            quad = np.float32([grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]])
            mat = cv2.getPerspectiveTransform(quad, dst)
            warped_blk = cv2.warpPerspective(
                blocked_u8,
                mat,
                (_CELL_SIZE, _CELL_SIZE),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
            if np.any(warped_blk[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN] != 0):
                raise ValueError("occluded")

            warped_bgr = cv2.warpPerspective(
                frame_bgr,
                mat,
                (_CELL_SIZE, _CELL_SIZE),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            warped_cells.append(warped_bgr)

    marks = [_classify_cell(cell) for cell in warped_cells]
    return tuple(marks)


def _validate_roi(roi_xywh, width: int, height: int) -> tuple[int, int, int, int]:
    """校验 ROI 整数四元组 (x, y, w, h) 且必须完全落在图像内。"""
    if not isinstance(roi_xywh, (tuple, list, np.ndarray)) or len(roi_xywh) != 4:
        raise ValueError("clipped")
    vals = []
    for v in roi_xywh:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError("clipped")
        vals.append(int(v))
    rx, ry, rw, rh = vals
    if rw < 16 or rh < 16 or rx < 0 or ry < 0 or (rx + rw) > width or (ry + rh) > height:
        raise ValueError("clipped")
    return rx, ry, rw, rh


def locate_pen(frame, roi_xywh, blocked) -> dict:
    """在固定取笔区 ROI 内检索一支横放的粗黑笔。

    返回：
    {
        "center_px": [x, y],
        "axis_deg": float,              # 相对图像 x 正向，归一到 [-90, 90)
        "ends_px": [[x1, y1], [x2, y2]] # 整幅图坐标，按 x 从小到大排序
    }

    错误码（ValueError）：
    - "missing"     : 取笔区无有效粗黑笔候选（空笔座、仅细线条或淡阴影）
    - "ambiguous"   : 取笔区出现两支及以上候选笔
    - "occluded"    : 遮挡掩膜覆盖笔体或占据取笔区主要视野
    - "clipped"     : ROI 非法越界，或笔体触及 ROI 边界被截断
    - "orientation" : 候选物体不够细长、弯曲或非横放，方向不可靠
    """
    frame_bgr, blocked_u8 = _validate_frame_and_blocked(frame, blocked, grid_error="clipped")
    h, w = frame_bgr.shape[:2]
    rx, ry, rw, rh = _validate_roi(roi_xywh, w, h)

    roi_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]
    roi_blk = blocked_u8[ry : ry + rh, rx : rx + rw] != 0

    free = ~roi_blk
    if float(free.mean()) < 0.50:
        raise ValueError("occluded")

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)

    bg_level = float(np.percentile(smooth[free], 85))
    # 用纸面亮部填充遮挡像素再估计局部背景，避免黑色夹爪拉低局部背景估值
    filled = smooth.copy()
    filled[roi_blk] = np.uint8(np.clip(round(bg_level), 0, 255))

    ksize = max(31, min(61, int(min(rw, rh) * 0.45) | 1))
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    local_bg = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, bg_kernel)
    local_bg = cv2.GaussianBlur(local_bg, (15, 15), 0).astype(np.float32)

    smooth_f = smooth.astype(np.float32)
    diff = local_bg - smooth_f

    abs_thresh = min(115.0, bg_level * 0.68) if bg_level >= 120.0 else bg_level * 0.65
    diff_min = 18.0 if bg_level >= 120.0 else 12.0
    dark = free & (smooth_f < abs_thresh) & (diff > np.maximum(diff_min, local_bg * 0.14))
    dark_u8 = dark.astype(np.uint8)

    # 9x9 椭圆核开运算滤除纸上细线条、格线及其交叉点，再条件膨胀恢复粗笔真实轮廓
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    seed = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, open_kernel)
    pen_mask = cv2.dilate(seed, open_kernel) & dark_u8

    blk_near = cv2.dilate(roi_blk.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pen_mask, connectivity=8)
    min_area = max(240, int(0.002 * rw * rh))

    candidates: list[int] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp_mask = labels == idx
        # 若任一粗暗候选与遮挡区邻接，优先判为被遮挡
        if np.any(comp_mask & blk_near):
            raise ValueError("occluded")
        candidates.append(idx)

    if not candidates:
        # 检查是否因大面积遮挡导致看不到笔
        center_blk = roi_blk[rh // 4 : (rh * 3) // 4, rw // 4 : (rw * 3) // 4]
        if float(roi_blk.mean()) > 0.12 or (center_blk.size > 0 and float(center_blk.mean()) > 0.08):
            raise ValueError("occluded")
        raise ValueError("missing")

    if len(candidates) >= 2:
        raise ValueError("ambiguous")

    main_idx = candidates[0]
    bx = int(stats[main_idx, cv2.CC_STAT_LEFT])
    by = int(stats[main_idx, cv2.CC_STAT_TOP])
    bw = int(stats[main_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[main_idx, cv2.CC_STAT_HEIGHT])
    area = int(stats[main_idx, cv2.CC_STAT_AREA])

    # 触及 ROI 四边视为被截断，不能可靠给出中心和两端点
    if bx <= 2 or by <= 2 or (bx + bw) >= (rw - 2) or (by + bh) >= (rh - 2):
        raise ValueError("clipped")

    comp = (labels == main_idx).astype(np.uint8)
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    max_diam = 2.0 * float(dist.max())

    ys, xs = np.nonzero(comp)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(pts)
    length = float(max(rect_w, rect_h))
    thickness = float(min(rect_w, rect_h))

    if max_diam < 7.0 or thickness < 8.0:
        raise ValueError("missing")

    fill_ratio = float(area) / max(length * max(thickness, 1.0), 1.0)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area) / max(hull_area, 1.0) if hull_area > 0.0 else 0.0

    center_roi, direction, lam1, lam2 = _pca_axis(pts)
    axis_deg = _normalize_axis_deg(math.degrees(math.atan2(direction[1], direction[0])))

    # 方向可靠性校验：必须细长、直杆、且为横放（[-45, 45] 度内）
    if (
        length / max(thickness, 1.0) < 2.4
        or lam1 / max(lam2, 1e-6) < 5.0
        or fill_ratio < 0.55
        or solidity < 0.72
        or abs(axis_deg) > 45.0
    ):
        raise ValueError("orientation")

    # 沿主轴投影求两端点与几何中心
    proj = (pts.astype(np.float64) - center_roi) @ direction
    t_min = float(proj.min())
    t_max = float(proj.max())

    end1_local = center_roi + t_min * direction
    end2_local = center_roi + t_max * direction
    center_local = 0.5 * (end1_local + end2_local)

    offset = np.array([float(rx), float(ry)], dtype=np.float64)
    end1 = end1_local + offset
    end2 = end2_local + offset
    center = center_local + offset

    ends_sorted = sorted((end1, end2), key=lambda p: (float(p[0]), float(p[1])))
    return {
        "center_px": [round(float(center[0]), 2), round(float(center[1]), 2)],
        "axis_deg": round(float(axis_deg), 2),
        "ends_px": [
            [round(float(ends_sorted[0][0]), 2), round(float(ends_sorted[0][1]), 2)],
            [round(float(ends_sorted[1][0]), 2), round(float(ends_sorted[1][1]), 2)],
        ],
    }
