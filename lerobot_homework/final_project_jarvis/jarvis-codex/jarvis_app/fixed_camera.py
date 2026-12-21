"""Read only the already upright raw wrist stream. No GUI overlays or actuator targets."""
import cv2
import numpy as np

from .fixed_vision import read_marks, locate_pen
from .pen_preview import _fit, _foreground
from .piece_vision import locate_robot_pieces, read_piece_board
from .piece_grid import find_grid
from .robot import check_cancel


def _board(frame):
    h,w = frame.shape[:2]
    scale = min(1.,800/w)
    small = cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    mask = _foreground(gray)
    grid = _fit(gray,mask)
    if grid is None:
        raise ValueError("grid")
    grid = (grid+.5)*[w/gray.shape[1],h/gray.shape[0]]-.5
    blocked = cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    return read_marks(frame,grid,blocked), grid


class FixedCamera:
    """Adapter for an existing WristView. One read needs three consistent frames."""
    def __init__(self, view, cancel, *, timeout=5):
        self.view, self.cancel, self.timeout = view, cancel, timeout
        self.keep_stable_frame = False
        self.stable_frame = None

    def _stable_pair(self, analyze, *, identity=None):
        count = 0
        reason = "unstable"
        for frame in self.view._fresh(self.cancel,self.timeout):
            check_cancel(self.cancel)
            try:
                value, points = analyze(frame)
            except ValueError as error:
                count, reason = 0, str(error)
                continue
            key = identity(value) if identity else (value if isinstance(value, tuple) else None)
            if (not count or shape != frame.shape or
                    np.linalg.norm(points-anchor,axis=-1).max() > max(3,frame.shape[1]*.006)
                    or key != previous):
                anchor, previous, shape, count = points, key, frame.shape, 0
            count += 1
            reason = "unstable"
            if count == 3:
                check_cancel(self.cancel)
                if self.keep_stable_frame:
                    self.stable_frame = frame
                return value, points
        raise ValueError(reason)

    def _stable(self, analyze):
        return self._stable_pair(analyze)[0]

    def read_marks(self):
        return self._stable(_board)

    def read_board(self):
        """读取连续 3 帧稳定的九宫格标记、4x4x2 像素网格与图像分辨率。"""
        def analyze(frame):
            marks, grid = _board(frame)
            h, w = frame.shape[:2]
            return (marks, (int(w), int(h))), grid

        (marks, res), grid = self._stable_pair(analyze)
        return {
            "marks": marks,
            "grid_px": np.asarray(grid, dtype=np.float64).round(2).tolist(),
            "resolution": [res[0], res[1]],
        }

    def locate_pen(self, roi_xywh):
        def analyze(frame):
            mask = _foreground(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            pen = locate_pen(frame,roi_xywh,mask)
            return pen,np.asarray(pen["ends_px"])
        return self._stable(analyze)

    def locate_pen_in_workspace(self, roi_xywh, *, exclude_quad=None):
        """在工作区 ROI 内定位粗黑笔，可选屏蔽已知棋盘四边形以防网格线干扰。"""
        quad_arr = None
        if exclude_quad is not None:
            quad_arr = np.asarray(exclude_quad, dtype=np.float64)
            if quad_arr.shape != (4, 2) or not np.isfinite(quad_arr).all():
                raise ValueError("exclude_quad 须为 (4, 2) 有限坐标数组")

        def analyze(frame):
            mask = _foreground(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if quad_arr is not None:
                poly_mask = np.zeros_like(mask)
                hull = cv2.convexHull(np.rint(quad_arr).astype(np.int32).reshape(-1, 1, 2))
                cv2.fillConvexPoly(poly_mask, hull, 255)
                poly_mask = cv2.dilate(poly_mask, np.ones((29, 29), np.uint8))
                mask = np.maximum(mask, poly_mask)
            pen = locate_pen(frame, roi_xywh, mask)
            h, w = frame.shape[:2]
            out = dict(pen)
            out["resolution"] = [int(w), int(h)]
            return out, np.asarray(pen["ends_px"])

        return self._stable(analyze)

    def read_piano_cue(self):
        from .toy_piano import piano_cue, locate
        def analyze(frame):
            w,h = frame.shape[1], frame.shape[0]
            try:
                return (w,h,"front"), locate(frame)
            except ValueError as exc:
                if str(exc) != "piano_missing":
                    raise
            center = piano_cue(frame)
            if abs(center[0]-w/2) < w*.18:
                raise ValueError("partial_center")
            side = "left" if center[0] < w/2 else "right"
            return (w,h,side), center.reshape(1,2)
        (w,h,side), points = self._stable_pair(analyze)
        result = {"resolution":(w,h), "center_px":points.mean(axis=0).round(2).tolist(), "side":side}
        if len(points)==8:
            result["upright_px"] = points.round(2).tolist()
        return result

    def read_piano(self):
        """读取连续 3 帧稳定的 8 键玩具琴像素位置。"""
        from .toy_piano import KeyTrack

        track = KeyTrack()
        for frame in self.view._fresh(self.cancel, self.timeout):
            check_cancel(self.cancel)
            try:
                result = track.update(frame)
            except ValueError as err:
                if str(err) == "piano_multiple":
                    raise
                continue
            if result:
                check_cancel(self.cancel)
                return result
        raise ValueError("piano_unstable" if track.samples else "piano_missing")

    def read_piece_board(self, robot_profile: dict | tuple[dict, ...], *, human_profile: dict | tuple[dict, ...] | None = None, n=3) -> dict:
        """读取连续 3 帧稳定的实体棋子标记、网格与图像分辨率。"""
        def analyze(frame):
            h, w = frame.shape[:2]
            scale = min(1.0, 800.0 / w)
            small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            mask = _foreground(gray)
            grid = find_grid(gray, mask, n)
            grid = (grid + 0.5) * [w / gray.shape[1], h / gray.shape[0]] - 0.5
            blocked = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            marks, indices = read_piece_board(frame, grid, blocked, robot_profile,
                                              human_profile=human_profile, with_indices=True, n=n)
            return (marks, indices, (int(w), int(h))), grid

        (marks, indices, res), grid = self._stable_pair(analyze)
        return {
            "marks": marks,
            "color_indices": indices,
            "grid_px": np.asarray(grid, dtype=np.float64).round(2).tolist(),
            "resolution": [res[0], res[1]],
        }

    def locate_robot_piece(
        self,
        workspace_quad,
        robot_profile: dict | tuple[dict, ...],
        *,
        exclude_quad=None,
        human_profile: dict | tuple[dict, ...] | None = None,
        preferred: int = 0,
        reference_px=None,
    ) -> dict:
        """在工作区内检索连续 3 帧稳定的己方待抓棋子。"""
        def analyze(frame):
            mask = _foreground(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            det = locate_robot_pieces(
                frame,
                workspace_quad,
                mask,
                robot_profile,
                exclude_quad=exclude_quad,
                human_profile=human_profile,
                preferred=preferred,
            )
            # The same candidate must pass all three frames of stability checks.
            if reference_px is not None:
                similar = [c for c in det["candidates"] if c["color_index"] == det["color_index"]
                           and c["score"] <= det["score"] + 0.12]
                if similar:
                    nearest = min(similar, key=lambda c: np.linalg.norm(
                        np.asarray(c["center_px"]) - reference_px))
                    det = {**det, **nearest}
            return det, np.asarray([det["center_px"]], dtype=np.float64)

        return self._stable_pair(analyze, identity=lambda det: det["color_index"])[0]
