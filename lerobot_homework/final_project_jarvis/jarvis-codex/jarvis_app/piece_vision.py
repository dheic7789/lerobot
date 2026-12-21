"""观察位通用实体棋子视觉定位与读盘纯视觉模块。

提供三个无状态、无副作用的纯视觉接口：
- sample_piece_profile(frame, roi_xywh, blocked) -> dict
  在指定 ROI 内自动分割前景棋子（纸团、瓶盖、积木块、橡皮块等），提取 CIE Lab 颜色与尺寸档案。
- locate_robot_pieces(frame, workspace_quad, blocked, robot_profile, *, exclude_quad=None, human_profile=None) -> dict
  在标定 1-2-3-4 工作区凸四边形内（自动排除棋盘区域与遮挡掩膜），检索待抓的己方棋子像素中心。
- read_piece_board(frame, grid_px, blocked, robot_profile, *, human_profile=None) -> tuple[str, ...]
  读取 N×N 棋盘。双方各传单个色样或色样元组。没有玩家色样时兼容手绘 O 或异色棋子。
  with_indices 可额外返回各格在所属一方色样中的序号，未指定色样或空格为 -1。

约定：
- 输入 frame 为已转正（运行时已完成 180 度旋转）的原始 BGR uint8 图像，本模块不做旋转，也不修改输入数组。
- 不含任何串口、相机、舵机或策略逻辑，仅依赖 NumPy 与 OpenCV。
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from .fixed_vision import (
    _CELL_MARGIN,
    _CELL_SIZE,
    _classify_cell,
    _validate_frame_and_blocked,
    _validate_grid,
)


def _as_finite_float_seq(raw, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != length:
        raise ValueError(f"{label} 须为长度为 {length} 的数值序列")
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
            raise ValueError(f"{label} 元素必须为数值")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{label} 不可包含 NaN 或 Inf")
        out.append(val)
    return tuple(out)


def validate_piece_profile(profile: dict, label: str = "piece_profile") -> dict:
    """校验棋子视觉档案结构与数值合法性，返回规范化副本。"""
    if not isinstance(profile, dict):
        raise ValueError(f"{label} 须为对象")

    lab = _as_finite_float_seq(profile.get("lab"), 3, f"{label}.lab")
    paper_lab = _as_finite_float_seq(profile.get("paper_lab"), 3, f"{label}.paper_lab")
    if any(not (0.0 <= v <= 255.0) for v in (*lab, *paper_lab)):
        raise ValueError(f"{label} Lab 分量须在 [0, 255] 内")

    def _num(key: str, lo: float, hi: float) -> float:
        raw = profile.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
            raise ValueError(f"{label}.{key} 必须为数值")
        val = float(raw)
        if not math.isfinite(val) or not (lo <= val <= hi):
            raise ValueError(f"{label}.{key} 须在 [{lo}, {hi}] 内（当前 {val}）")
        return val

    delta_paper = _num("delta_paper", 12.0, 500.0)
    area_px = _num("area_px", 80.0, 500000.0)
    radius_px = _num("radius_px", 5.0, 1000.0)
    color_tol = _num("color_tol", 18.0, 65.0)

    return {
        "lab": [round(lab[0], 2), round(lab[1], 2), round(lab[2], 2)],
        "paper_lab": [round(paper_lab[0], 2), round(paper_lab[1], 2), round(paper_lab[2], 2)],
        "delta_paper": round(delta_paper, 2),
        "area_px": round(area_px, 2),
        "radius_px": round(radius_px, 2),
        "color_tol": round(color_tol, 2),
    }


def _validate_roi_box(roi_xywh, width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(roi_xywh, (tuple, list, np.ndarray)) or len(roi_xywh) != 4:
        raise ValueError("roi_xywh 须为 4 元整数 [x, y, w, h]")
    vals: list[int] = []
    for v in roi_xywh:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError("roi_xywh 须全部为整数")
        vals.append(int(v))
    rx, ry, rw, rh = vals
    if rw < 16 or rh < 16 or rx < 0 or ry < 0 or rx + rw > width or ry + rh > height:
        raise ValueError(f"选取框 {vals} 过小或超出图像边界 ({width}x{height})")
    return rx, ry, rw, rh


def _validate_workspace_quad(workspace_quad, width: int, height: int) -> np.ndarray:
    try:
        quad = np.asarray(workspace_quad, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("workspace_quad 格式无效") from exc
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError("workspace_quad 须为 (4, 2) 有限坐标")
    if (
        quad[:, 0].min() < 0.0
        or quad[:, 0].max() > float(width - 1)
        or quad[:, 1].min() < 0.0
        or quad[:, 1].max() > float(height - 1)
    ):
        raise ValueError("workspace_quad 超出图像边界")
    edges = np.roll(quad, -1, axis=0) - quad
    next_edges = np.roll(edges, -1, axis=0)
    crosses = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    if np.any(crosses <= 0.0):
        raise ValueError("workspace_quad 必须为顺时针凸四边形")
    area = 0.5 * abs(float(np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - quad[:, 1] * np.roll(quad[:, 0], -1))))
    if area < 400.0:
        raise ValueError("workspace_quad 面积过小")
    return quad


def _estimate_paper_lab(lab_img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """从有效像素中取最亮 40% 且低色度像素估计白纸基准 CIE Lab。"""
    pts = lab_img[valid_mask > 0]
    if len(pts) < 20:
        raise ValueError("无法从画面中估计白纸背景颜色（有效像素不足）")
    l_vals = pts[:, 0]
    l_thresh = float(np.percentile(l_vals, 60))
    bright = pts[l_vals >= l_thresh]
    if len(bright) < 10:
        bright = pts
    # 尽量选择中性低色度区域作为纸面参考
    chroma = np.hypot(bright[:, 1] - 128.0, bright[:, 2] - 128.0)
    c_thresh = float(np.percentile(chroma, 70))
    neutral = bright[chroma <= c_thresh]
    if len(neutral) >= 8:
        bright = neutral
    return np.median(bright, axis=0).astype(np.float64)


def _adapted_target_lab(profile: dict, live_paper_lab: np.ndarray) -> np.ndarray:
    """根据实时白纸色温/亮度漂移自适应修正目标棋子 Lab。"""
    ref_lab = np.asarray(profile["lab"], dtype=np.float64)
    ref_paper = np.asarray(profile["paper_lab"], dtype=np.float64)
    shift = np.clip(live_paper_lab - ref_paper, -35.0, 35.0)
    return np.clip(ref_lab + 0.7 * shift, 0.0, 255.0)


def sample_piece_profile(frame, roi_xywh, blocked) -> dict:
    """在指定 ROI 内自动分割单个棋子前景，提取颜色、对比度与面积尺寸档案。"""
    frame_bgr, blocked_u8 = _validate_frame_and_blocked(frame, blocked, grid_error="frame")
    h, w = frame_bgr.shape[:2]
    rx, ry, rw, rh = _validate_roi_box(roi_xywh, w, h)

    roi_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]
    roi_blk = blocked_u8[ry : ry + rh, rx : rx + rw]
    free_mask = (roi_blk == 0).astype(np.uint8)
    if int(free_mask.sum()) < max(64, int(0.25 * rw * rh)):
        raise ValueError("取样区域大部分被遮挡，请移开机械臂或杂物后重试")

    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)

    # 优先从 ROI 四周 15% 环带取最亮 60% 像素估计纸面 Lab
    bx = max(2, int(round(rw * 0.15)))
    by = max(2, int(round(rh * 0.15)))
    ring_mask = np.ones((rh, rw), dtype=np.uint8)
    if rh > 2 * by + 4 and rw > 2 * bx + 4:
        ring_mask[by : rh - by, bx : rw - bx] = 0
    ring_valid = (ring_mask > 0) & (free_mask > 0)
    if int(ring_valid.sum()) >= 30:
        ring_pts = roi_lab[ring_valid]
        l_cut = float(np.percentile(ring_pts[:, 0], 40))
        bright = ring_pts[ring_pts[:, 0] >= l_cut]
        paper_lab = np.median(bright if len(bright) >= 10 else ring_pts, axis=0).astype(np.float64)
    else:
        pts = roi_lab[free_mask > 0]
        l_cut = float(np.percentile(pts[:, 0], 70))
        bright = pts[pts[:, 0] >= l_cut]
        paper_lab = np.median(bright if len(bright) >= 10 else pts, axis=0).astype(np.float64)

    d_paper = np.linalg.norm(roi_lab - paper_lab[None, None, :], axis=2)
    l_drop = paper_lab[0] - roi_lab[:, :, 0]
    p95 = float(np.percentile(d_paper[free_mask > 0], 95))
    thr = max(14.0, min(28.0, 0.45 * p95))

    fg = ((d_paper > thr) | (l_drop > 20.0)) & (free_mask > 0)
    fg_u8 = fg.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg_u8[roi_blk != 0] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((fg_u8 > 0).astype(np.uint8), connectivity=8)
    roi_cx = (rw - 1) * 0.5
    roi_cy = (rh - 1) * 0.5
    best = None
    best_score = -1.0

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 100:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        touches = (
            (1 if x <= 0 else 0)
            + (1 if y <= 0 else 0)
            + (1 if x + bw >= rw else 0)
            + (1 if y + bh >= rh else 0)
        )
        # 面积几乎填满整个 ROI 框或三边以上大范围贴边时多半为桌面/边框误检
        if touches >= 3 and area > 0.75 * rw * rh:
            continue
        comp_mask = (labels == idx).astype(np.uint8)
        ys, xs = np.nonzero(comp_mask)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
        solidity = float(area) / max(hull_area, 1.0)
        if solidity < 0.38:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        dist_center = math.hypot(cx - roi_cx, cy - roi_cy) / max(math.hypot(rw, rh), 1.0)
        score = float(area) / (1.0 + 1.5 * dist_center)
        if score > best_score:
            best_score = score
            best = (idx, area, x, y, bw, bh, cx, cy, comp_mask)

    if best is None:
        raise ValueError("选取框内未检测到清晰棋子（请确认棋子完整放在白纸上且未被遮挡）")

    _, area, bx0, by0, bw, bh, cx, cy, comp_mask = best
    eroded = cv2.erode(comp_mask, np.ones((3, 3), np.uint8))
    core_mask = eroded if int(eroded.sum()) >= 25 else comp_mask
    core_lab = np.median(roi_lab[core_mask > 0], axis=0).astype(np.float64)

    delta_paper = float(np.linalg.norm(core_lab - paper_lab))
    if delta_paper < 15.0:
        raise ValueError("该棋子与白纸对比度不足，请换彩色/深色棋子或在纸团上涂色")

    radius_px = math.sqrt(float(area) / math.pi)
    color_tol = float(np.clip(max(24.0, 0.55 * delta_paper), 24.0, 48.0))
    profile = {
        "lab": [round(float(v), 2) for v in core_lab],
        "paper_lab": [round(float(v), 2) for v in paper_lab],
        "delta_paper": round(delta_paper, 2),
        "area_px": round(float(area), 2),
        "radius_px": round(radius_px, 2),
        "color_tol": round(color_tol, 2),
    }

    return {
        "center_px": [round(rx + cx, 2), round(ry + cy, 2)],
        "bbox_px": [int(rx + bx0), int(ry + by0), int(bw), int(bh)],
        "profile": profile,
        "resolution": [int(w), int(h)],
    }


def _profiles(raw, role):
    profiles = raw if isinstance(raw, tuple) else (raw,)
    if not profiles:
        raise ValueError("棋子色样不能为空")
    return tuple(validate_piece_profile(p, role) for p in profiles)


def _stock_distance(lab, profile, adapted):
    """Chromatic stock needs evidence of its colour, even in a deep shadow."""
    ref = np.asarray(profile["lab"], dtype=np.float64)
    direction = ref[1:] - 128.0
    strength = float(np.linalg.norm(direction))
    distance = np.linalg.norm(lab - adapted, axis=-1)
    if strength < 18:
        # A neutral/black reference cannot be tested by hue.
        return distance
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    projection = (a * direction[0] + b * direction[1]) / strength
    colour = ((projection >= max(10.0, 0.38 * strength))
              & (projection >= 0.78 * np.hypot(a, b)))
    # The paper and a crumpled piece need not share the same illumination.
    # Allow the original sample too, but never admit neutral pixels by L alone.
    distance = np.minimum(distance, np.linalg.norm(lab - ref, axis=-1))
    return np.where(colour, distance, np.inf)


def locate_robot_pieces(
    frame,
    workspace_quad,
    blocked,
    robot_profile: dict | tuple[dict, ...],
    *,
    exclude_quad=None,
    human_profile: dict | tuple[dict, ...] | None = None,
    preferred: int = 0,
) -> dict:
    """在标定工作区凸四边形内（排除棋盘区域与遮挡掩膜）检索己方待抓棋子。"""
    frame_bgr, blocked_u8 = _validate_frame_and_blocked(frame, blocked, grid_error="frame")
    h, w = frame_bgr.shape[:2]
    ws_quad = _validate_workspace_quad(workspace_quad, w, h)
    profiles = _profiles(robot_profile,"robot_profile")
    if not 0 <= preferred < len(profiles):
        raise ValueError("首选棋子颜色越界")
    humans = _profiles(human_profile,"human_profile") if human_profile is not None else ()

    search_mask = np.zeros((h, w), dtype=np.uint8)
    ws_poly = np.rint(ws_quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(search_mask, ws_poly, 255)
    search_mask[blocked_u8 != 0] = 0

    ex_poly = None
    if exclude_quad is not None:
        try:
            ex_arr = np.asarray(exclude_quad, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("exclude_quad 格式无效") from exc
        if ex_arr.shape != (4, 2) or not np.isfinite(ex_arr).all():
            raise ValueError("exclude_quad 须为 (4, 2) 有限坐标")
        ex_poly = np.rint(ex_arr).astype(np.int32).reshape(-1, 1, 2)
        ex_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(ex_mask, ex_poly, 255)
        ex_mask = cv2.dilate(ex_mask, np.ones((51, 51), np.uint8))  # 向外安全扩约 25 px
        search_mask[ex_mask != 0] = 0

    if int((search_mask > 0).sum()) < 200:
        raise ValueError("piece_missing")

    lab_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    live_paper = _estimate_paper_lab(lab_img, search_mask)
    targets = np.array([_adapted_target_lab(p, live_paper) for p in profiles])
    human_targets = [_adapted_target_lab(p,live_paper) for p in humans]

    # Only evaluate candidate colours on the foreground outside the board.
    region = search_mask > 0
    d_paper = np.linalg.norm(lab_img[region] - live_paper, axis=1)
    foreground = d_paper > max(14.0, 0.35 * min(p["delta_paper"] for p in profiles))
    region[region] = foreground
    pixels = lab_img[region]
    d_paper = d_paper[foreground]
    d_human = None
    for human, target in zip(humans, human_targets, strict=True):
        distance = _stock_distance(pixels, human, target)
        d_human = distance if d_human is None else np.minimum(d_human, distance)
    fg_match = np.zeros(len(pixels), dtype=bool)
    for profile, target in zip(profiles, targets):
        d_robot = _stock_distance(pixels, profile, target)
        matches = ((d_paper > max(14.0, 0.35 * profile["delta_paper"]))
                   & (d_robot < profile["color_tol"] * 1.15))
        if d_human is not None:
            matches &= (d_robot + 4.0) < d_human
        fg_match |= matches
    fg_u8 = np.zeros((h,w), dtype=np.uint8)
    fg_u8[region] = fg_match.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg_u8[search_mask == 0] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((fg_u8 > 0).astype(np.uint8), connectivity=8)
    min_area = max(80.0, 0.22 * min(p["area_px"] for p in profiles))
    max_area = 4.2 * max(p["area_px"] for p in profiles)
    ws_contour = ws_quad.astype(np.float32).reshape(-1, 1, 2)
    ex_contour = ex_arr.astype(np.float32).reshape(-1, 1, 2) if exclude_quad is not None else None

    candidates: list[dict] = []
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if not (min_area <= area <= max_area):
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / max(float(min(bw, bh)), 1.0)
        if aspect > 2.8:
            continue

        comp_mask = (labels == idx).astype(np.uint8)
        ys, xs = np.nonzero(comp_mask)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
        solidity = area / max(hull_area, 1.0)
        if solidity < 0.40:
            continue

        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        if cv2.pointPolygonTest(ws_contour, (cx, cy), False) < 0.0:
            continue
        if ex_contour is not None:
            # pointPolygonTest(..., True) > 0 在多边形内部，负值为到边距离；排除 <= 25 px 缓冲区
            signed_dist = float(cv2.pointPolygonTest(ex_contour, (cx, cy), True))
            if signed_dist > -25.0:
                continue

        eroded = cv2.erode(comp_mask, np.ones((3, 3), np.uint8))
        core_mask = eroded if int(eroded.sum()) >= 20 else comp_mask
        core_lab = np.median(lab_img[core_mask > 0], axis=0).astype(np.float64)
        distances = np.array([float(_stock_distance(core_lab, p, t))
                              for p, t in zip(profiles, targets, strict=True)])
        color_index = int(distances.argmin())
        r_prof = profiles[color_index]
        color_dist = float(distances[color_index])
        if not math.isfinite(color_dist):
            continue
        # A sliver cut off by the workspace can have a plausible area but its
        # centroid is not the grasp centre. Check clearance using taught size.
        radius = r_prof["radius_px"]
        if cv2.pointPolygonTest(ws_contour, (cx, cy), True) < 0.9 * radius:
            continue
        if ex_contour is not None and signed_dist > -(25 + 0.75 * radius):
            continue
        # Reject rings, thin fragments and shadows whose centre is empty.
        half = max(2, int(0.28 * radius))
        x, y = int(round(cx)), int(round(cy))
        if comp_mask[y-half:y+half+1, x-half:x+half+1].mean() < 0.50:
            continue
        if not 0.22 * r_prof["area_px"] <= area <= 4.2 * r_prof["area_px"]:
            continue
        if len(profiles)>1 and np.sort(distances)[1] <= color_dist + 4.0:
            continue
        if color_dist > r_prof["color_tol"] * 1.15:
            continue
        if human_targets:
            human_dist = min(float(_stock_distance(core_lab, h_profile, t))
                             for h_profile, t in zip(humans, human_targets, strict=True))
            if color_dist + 4.0 >= human_dist:
                continue

        area_ratio = area / max(r_prof["area_px"], 1.0)
        area_penalty = abs(math.log(max(area_ratio, 1e-3)))
        score = color_dist / max(r_prof["color_tol"], 1.0) + 0.55 * area_penalty
        candidates.append(
            {
                "center_px": [round(cx, 2), round(cy, 2)],
                "area_px": round(area, 2),
                "radius_px": round(math.sqrt(area / math.pi), 2),
                "color_dist": round(color_dist, 2),
                "color_index": color_index,
                "score": round(score, 4),
            }
        )

    if not candidates:
        raise ValueError("piece_missing")

    candidates.sort(key=lambda c: ((c["color_index"] - preferred) % len(profiles), c["score"]))
    best = candidates[0]
    return {
        "center_px": list(best["center_px"]),
        "color_index": best["color_index"],
        "area_px": best["area_px"],
        "radius_px": best["radius_px"],
        "score": best["score"],
        "candidates": candidates,
        "count": len(candidates),
        "resolution": [int(w), int(h)],
    }


def _has_white_paper_hole(warped_bgr: np.ndarray, board_paper_lab: np.ndarray) -> bool:
    """确认 fixed_vision._classify_cell 判定的空心 O 内部中心确实存在接近白纸的孔洞。"""
    inner = warped_bgr[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN]
    inner_lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float64)
    d_paper = np.linalg.norm(inner_lab - board_paper_lab[None, None, :], axis=2)
    l_drop = board_paper_lab[0] - inner_lab[:, :, 0]
    fg = ((d_paper > 18.0) | (l_drop > 20.0)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return False
    best_hole = None
    best_area = 0.0
    for c, h in zip(contours, hierarchy[0]):
        if h[3] >= 0:
            area = float(cv2.contourArea(c))
            if area > best_area:
                best_area = area
                best_hole = c
    if best_hole is None or best_area < 100.0:
        return False
    hole_mask = np.zeros(inner.shape[:2], dtype=np.uint8)
    cv2.drawContours(hole_mask, [best_hole], -1, 255, -1)
    hole_lab = np.median(inner_lab[hole_mask > 0], axis=0)
    return (
        float(np.linalg.norm(hole_lab - board_paper_lab)) <= 32.0
        and float(hole_lab[0]) >= float(board_paper_lab[0]) - 28.0
    )


def read_piece_board(
    frame,
    grid_px,
    blocked,
    robot_profile: dict | tuple[dict, ...],
    *,
    human_profile: dict | tuple[dict, ...] | None = None,
    with_indices: bool = False,
    n: int = 3,
) -> tuple:
    """读取 N×N 棋盘，按行优先返回格子状态。"""
    frame_bgr, blocked_u8 = _validate_frame_and_blocked(frame, blocked, grid_error="grid")
    h, w = frame_bgr.shape[:2]
    grid = _validate_grid(grid_px, w, h, n=n)
    profiles = _profiles(robot_profile,"robot_profile")
    humans = _profiles(human_profile,"human_profile") if human_profile is not None else ()

    dst = np.float32(
        [
            [0.0, 0.0],
            [float(_CELL_SIZE - 1), 0.0],
            [float(_CELL_SIZE - 1), float(_CELL_SIZE - 1)],
            [0.0, float(_CELL_SIZE - 1)],
        ]
    )

    warped_cells: list[np.ndarray] = []
    inner_labs: list[np.ndarray] = []
    for i in range(n):
        for j in range(n):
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
            inner_blk = warped_blk[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN]
            if float((inner_blk != 0).mean()) > 0.05:
                raise ValueError("occluded")

            warped_bgr = cv2.warpPerspective(
                frame_bgr,
                mat,
                (_CELL_SIZE, _CELL_SIZE),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            warped_cells.append(warped_bgr)
            inner = warped_bgr[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN]
            inner_labs.append(cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float64))

    # 汇总全部格子内部最亮 35% 像素估计实时整盘白纸 Lab
    all_pts = np.concatenate([lab.reshape(-1, 3) for lab in inner_labs], axis=0)
    l_cut = float(np.percentile(all_pts[:, 0], 65))
    bright_pts = all_pts[all_pts[:, 0] >= l_cut]
    if len(bright_pts) < 30:
        bright_pts = all_pts
    board_paper_lab = np.median(bright_pts, axis=0).astype(np.float64)
    paper_bgr = cv2.cvtColor(
        np.uint8([[np.clip(np.round(board_paper_lab), 0, 255)]]),
        cv2.COLOR_LAB2BGR,
    )[0, 0]

    targets = np.array([_adapted_target_lab(p, board_paper_lab) for p in profiles])
    human_targets = np.array([_adapted_target_lab(p, board_paper_lab) for p in humans])

    inner_area = float((_CELL_SIZE - 2 * _CELL_MARGIN) ** 2)
    fg_thresh = max(14.0, 0.32 * min(p["delta_paper"] for p in profiles + humans))

    marks: list[str] = []
    indices = [-1] * (n*n)
    for warped_bgr, inner_lab in zip(warped_cells, inner_labs, strict=True):
        d_paper = np.linalg.norm(inner_lab - board_paper_lab[None, None, :], axis=2)
        l_drop = board_paper_lab[0] - inner_lab[:, :, 0]
        fg = ((d_paper > fg_thresh) | (l_drop > 22.0)).astype(np.uint8) * 255
        clean_warped = warped_bgr
        # 剥离贴靠格子四边且低色度的粗黑格线，避免紧凑棋盘的粗边框侵入检测区导致空格误判。
        chroma = np.hypot(inner_lab[:, :, 1] - 128.0, inner_lab[:, :, 2] - 128.0)
        neutral_dark = ((fg > 0) & (chroma <= 16.0) & (l_drop > 18.0)).astype(np.uint8)
        if int(neutral_dark.sum()) > 0:
            _, nd_labels = cv2.connectedComponents(neutral_dark, connectivity=8)
            edge_ids = set(np.unique(nd_labels[0, :]).tolist())
            edge_ids.update(np.unique(nd_labels[-1, :]).tolist())
            edge_ids.update(np.unique(nd_labels[:, 0]).tolist())
            edge_ids.update(np.unique(nd_labels[:, -1]).tolist())
            edge_ids.discard(0)
            if edge_ids:
                edge_mask = np.isin(nd_labels, list(edge_ids))
                fg[edge_mask] = 0
                clean_warped = warped_bgr.copy()
                clean_warped[_CELL_MARGIN:-_CELL_MARGIN, _CELL_MARGIN:-_CELL_MARGIN][edge_mask] = paper_bgr
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_ratio = float((fg > 0).sum()) / inner_area

        if fg_ratio < 0.012:
            if not humans:
                try:
                    cls = _classify_cell(clean_warped)
                except ValueError:
                    cls = ""
                if cls == "O" and _has_white_paper_hole(clean_warped, board_paper_lab):
                    marks.append("O")
                    continue
            marks.append("")
            continue

        # 提取最大连通域核心颜色
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((fg > 0).astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            marks.append("")
            continue
        order = sorted(range(1, num_labels), key=lambda k: int(stats[k, cv2.CC_STAT_AREA]), reverse=True)
        main_mask = (labels == order[0]).astype(np.uint8)
        main_area = int(stats[order[0], cv2.CC_STAT_AREA])
        # 双方均为实体棋子时，零散阴影的面积不能相加充当一颗棋子。
        # 手绘 O 模式保留原有细线、白孔判定。
        if humans and main_area < 0.025 * inner_area:
            marks.append("")
            continue
        eroded = cv2.erode(main_mask, np.ones((3, 3), np.uint8))
        core_mask = eroded if int(eroded.sum()) >= 20 else main_mask
        blob_lab = np.median(inner_lab[core_mask > 0], axis=0).astype(np.float64)
        distances = np.linalg.norm(targets - blob_lab, axis=1)
        color_index = int(distances.argmin())
        r_prof = profiles[color_index]
        d_robot = float(distances[color_index])
        if humans:
            # 在双方全部色样中统一比较最相近和次相近的颜色。
            all_distances = np.concatenate((distances,np.linalg.norm(human_targets-blob_lab,axis=1)))
            best, second = np.argsort(all_distances)[:2]
            if (all_distances[best]+4.0 >= all_distances[second] or
                    all_distances[best] > (profiles+humans)[best]["color_tol"] * 1.35):
                raise ValueError("piece_ambiguous")
            is_robot = best < len(profiles)
            indices[len(marks)] = int(best if is_robot else best-len(profiles))
            marks.append("X" if is_robot else "O")
            continue

        # 通用混合模式：优先检查手绘空心 O（有内部白孔），防止黑纸团与黑笔 O 混淆
        try:
            ink_cls = _classify_cell(clean_warped)
        except ValueError:
            ink_cls = ""
        if ink_cls == "O" and _has_white_paper_hole(clean_warped, board_paper_lab):
            marks.append("O")
            continue

        if d_robot <= r_prof["color_tol"] * 1.25 and fg_ratio >= 0.025 and main_area >= 120:
            if len(profiles)>1 and np.sort(distances)[1] <= d_robot+4:
                raise ValueError("piece_ambiguous")
            indices[len(marks)] = color_index
            marks.append("X")
        elif d_robot > r_prof["color_tol"] * 1.15 and main_area >= 120:
            marks.append("O")
        else:
            raise ValueError("piece_ambiguous")

    return (tuple(marks), tuple(indices)) if with_indices else tuple(marks)
