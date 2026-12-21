"""观察位 5 点视觉平面「通用实体棋子」全链路离线单元测试。

纯离线安全：仅使用内存 FakeBus / FakeRobot 与合成 NumPy / OpenCV 图像，
绝不打开真实串口、相机、麦克风或扬声器，也绝不驱动任何物理舵机。
"""

from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import shutil
from threading import Event
from time import monotonic
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from .connect_k import DEFAULT, Rules
from . import chess_desk
from . import fixed_camera as fc
from . import piece_vision as pv
from . import plane_desk as pd
from . import plane_map as pm
from . import plane_teach as pt
from .piece_colors import AmbiguousColors, Choice, parse_choice, listen_choice, apply_choice
from .check_fixed_desk import FakeBus, FakeRobot
from .fixed_rig import DEFAULT_RANGES, _check_pose_bounds
from .preflight import load_ranges
from .stage.teaching import MARGIN


RESOLUTION = (1280, 720)
WORKSPACE_QUAD = np.array(
    [[140.0, 70.0], [1140.0, 70.0], [1140.0, 650.0], [140.0, 650.0]],
    dtype=np.float64,
)
EMPTY_JAW = 386
OPEN_JAW = 398  # 刻意与观察位 empty_jaw 不同，验证纯 J6 切换不混动
HOLD_JAW = 455
OBSERVE_POSE = (531, 410, 698, 803, 269, EMPTY_JAW)


def _pose_at_px(px: tuple[float, float], level: str, jaw: int) -> list[int]:
    s = (float(px[0]) - 140.0) / 1000.0
    t = (float(px[1]) - 70.0) / 580.0
    j1 = 600.0 - 140.0 * s
    j2 = (440.0 if level == "up" else 475.0) + 30.0 * t + 8.0 * s * (1.0 - s) * 4.0
    j3 = (730.0 if level == "up" else 765.0) + 20.0 * t
    j4 = (760.0 if level == "up" else 748.0) - 20.0 * t
    j5 = 269.0
    return [int(round(j1)), int(round(j2)), int(round(j3)), int(round(j4)), int(round(j5)), int(jaw)]


def _draw_irregular_token(img: np.ndarray, center: tuple[float, float], color_bgr: tuple[int, int, int], seed: int = 1, radius: int = 18):
    """在图像上绘制不规则揉皱纸团/彩色棋子纹理。"""
    cx, cy = int(round(center[0])), int(round(center[1]))
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
    radii = radius * rng.uniform(0.80, 1.15, size=len(angles))
    pts = np.column_stack((cx + radii * np.cos(angles), cy + radii * np.sin(angles)))
    cv2.fillPoly(img, [np.rint(pts).astype(np.int32)], color_bgr)
    # 添加局部折痕亮暗纹理模拟纸团立体感
    cv2.line(img, (cx - radius // 3, cy - radius // 4), (cx + radius // 4, cy + radius // 3),
             tuple(max(0, c - 25) for c in color_bgr), 2)


def _grid_points(origin: tuple[float, float], cell: float, angle_deg: float = 0.0, n=3) -> np.ndarray:
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)
    ox, oy = origin
    grid = np.zeros((n+1, n+1, 2), dtype=np.float64)
    for r in range(n+1):
        for c in range(n+1):
            grid[r, c, 0] = ox + c * cell * ux + r * cell * vx
            grid[r, c, 1] = oy + c * cell * uy + r * cell * vy
    return grid


def _render_piece_scene(
    board_marks: tuple[str, ...],
    *,
    robot_tokens: list[tuple[float, float]] = (),
    human_tokens: list[tuple[float, float]] = (),
    robot_color: tuple[int, int, int] = (205, 85, 35),     # 亮蓝纸团 (BGR)
    human_color: tuple[int, int, int] = (45, 55, 210),     # 红色纸团 (BGR)
    human_mode: str = "token",                             # "token" | "ink_o"
    board_origin: tuple[float, float] = (650.0, 110.0),
    cell_size: float = 135.0,
    board_angle: float = 4.0,
    paper_bgr: tuple[int, int, int] = (242, 242, 240),
    light_gain: float = 1.0,
    light_bias: tuple[int, int, int] = (0, 0, 0),
    include_board: bool = True,
    include_piano: bool = False,
    stock_colors=None,
    cell_colors=None,
) -> tuple[np.ndarray, np.ndarray]:
    img = np.empty((RESOLUTION[1], RESOLUTION[0], 3), dtype=np.uint8)
    img[:, :] = np.array(paper_bgr, dtype=np.uint8)

    def shift_color(bgr):
        return tuple(int(np.clip(c * light_gain + b, 0, 255)) for c, b in zip(bgr, light_bias, strict=True))

    img[:, :] = np.array(shift_color(paper_bgr), dtype=np.uint8)
    n = math.isqrt(len(board_marks))
    grid = _grid_points(board_origin, cell_size, board_angle, n)

    if include_board:
        for i in range(n+1):
            p0 = tuple(np.rint(grid[0, i]).astype(int))
            p1 = tuple(np.rint(grid[n, i]).astype(int))
            cv2.line(img, p0, p1, shift_color((25, 25, 25)), 5)
            q0 = tuple(np.rint(grid[i, 0]).astype(int))
            q1 = tuple(np.rint(grid[i, n]).astype(int))
            cv2.line(img, q0, q1, shift_color((25, 25, 25)), 5)
        for idx, mark in enumerate(board_marks):
            r, c = divmod(idx, n)
            center = 0.25 * (grid[r, c] + grid[r, c + 1] + grid[r + 1, c + 1] + grid[r + 1, c])
            cx, cy = float(center[0]), float(center[1])
            if mark == "X":
                _draw_irregular_token(img, (cx, cy), shift_color((cell_colors or {}).get(idx,robot_color)), seed=100 + idx)
            elif mark == "O":
                if human_mode == "ink_o":
                    cv2.circle(img, (int(round(cx)), int(round(cy))), 30, shift_color((22, 22, 22)), 6)
                else:
                    _draw_irregular_token(img, (cx, cy), shift_color((cell_colors or {}).get(idx,human_color)), seed=200 + idx)

    for k, pt in enumerate(robot_tokens):
        _draw_irregular_token(img, pt, shift_color((stock_colors or {}).get(pt,robot_color)), seed=300 + k)
    for k, pt in enumerate(human_tokens):
        _draw_irregular_token(img, pt, shift_color(human_color), seed=400 + k)

    if include_piano:
        kx0, pitch, gy = 180, 56, 560
        cv2.rectangle(img, (kx0 - 36, gy - 74), (kx0 + 7 * pitch + 36, gy + 42), (252, 252, 252), -1)
        cv2.rectangle(img, (kx0 - 36, gy + 42), (kx0 + 7 * pitch + 36, gy + 66), (20, 20, 225), -1)
        for i in range(8):
            cx = kx0 + i * pitch
            cv2.rectangle(img, (cx - 6, gy - 6), (cx + 6, gy + 6), (20, 20, 225), -1)
        for i in range(7):
            gx = kx0 + int((i + 0.5) * pitch)
            cv2.rectangle(img, (gx - 9, gy - 72), (gx + 9, gy - 40), (15, 15, 15), -1)

    return img, grid


class FakePieceView:
    def __init__(self, state: dict):
        self.state = state
        self.error = ""
        self.stamp = monotonic()
        self.seq = 1
        self.overlay = False
        self.overlay_note = ""

    def _fresh(self, cancel: Event, timeout: float):
        for _ in range(15):
            if cancel.is_set():
                return
            self.seq += 1
            self.stamp = monotonic()
            img, _ = _render_piece_scene(
                self.state["board"],
                cell_size=self.state.get("cell_size", 135.),
                robot_tokens=self.state.get("robot_tokens", []),
                human_tokens=self.state.get("human_tokens", []),
                robot_color=self.state.get("robot_color", (205, 85, 35)),
                human_color=self.state.get("human_color", (45, 55, 210)),
                human_mode=self.state.get("human_mode", "token"),
                board_origin=self.state.get("board_origin", (650.0, 110.0)),
                include_board=self.state.get("include_board", True),
                include_piano=self.state.get("include_piano", False),
                stock_colors=self.state.get("stock_colors"),
                cell_colors=self.state.get("cell_colors"),
            )
            yield img

    def close(self):
        pass


class PiecePlaneTest(TestCase):
    def setUp(self):
        self.ranges, self.digest = load_ranges(DEFAULT_RANGES)
        self.tmp_root = Path(__file__).resolve().parents[1] / "runtime" / f"_test_piece_plane_{id(self)}"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.rig_path = self.tmp_root / "visual_plane.json"
        self.clock = 0.0

        def tick():
            self.clock += 0.08
            return self.clock

        self.enterContext(patch("jarvis_app.stage.supervised.monotonic", side_effect=tick))
        self.enterContext(patch("jarvis_app.fixed_desk.monotonic", side_effect=tick))
        self.enterContext(patch("jarvis_app.plane_desk.monotonic", side_effect=tick))

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def _cancel(self):
        ev = Event()
        self.enterContext(patch.object(ev, "wait", return_value=False))
        return ev

    def _make_base_profiles(self, robot_color=(205, 85, 35), human_color=(45, 55, 210)):
        img, _ = _render_piece_scene(
            ("",) * 9,
            robot_tokens=[(260.0, 180.0)],
            human_tokens=[(260.0, 310.0)],
            robot_color=robot_color,
            human_color=human_color,
            include_board=False,
        )
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        r_det = pv.sample_piece_profile(img, (210, 130, 100, 100), blocked)
        h_det = pv.sample_piece_profile(img, (210, 260, 100, 100), blocked)
        return r_det, h_det

    def _make_piece_rig_dict(self, *, with_human_profile: bool = True, with_piano: bool = False) -> dict:
        r_det, h_det = self._make_base_profiles()
        ref_px = r_det["center_px"]
        anchors = {
            "tl": {"pixel": [140.0, 70.0], "up": _pose_at_px((140.0, 70.0), "up", 430), "down": _pose_at_px((140.0, 70.0), "down", 430)},
            "tr": {"pixel": [1140.0, 70.0], "up": _pose_at_px((1140.0, 70.0), "up", 430), "down": _pose_at_px((1140.0, 70.0), "down", 430)},
            "br": {"pixel": [1140.0, 650.0], "up": _pose_at_px((1140.0, 650.0), "up", 430), "down": _pose_at_px((1140.0, 650.0), "down", 430)},
            "bl": {"pixel": [140.0, 650.0], "up": _pose_at_px((140.0, 650.0), "up", 430), "down": _pose_at_px((140.0, 650.0), "down", 430)},
            "center": {"pixel": [640.0, 360.0], "up": _pose_at_px((640.0, 360.0), "up", 430), "down": _pose_at_px((640.0, 360.0), "down", 430)},
        }
        piece_grasp = {
            "ref_center_px": ref_px,
            "robot_profile": r_det["profile"],
            "ref_piece_up": _pose_at_px(tuple(ref_px), "up", OPEN_JAW),
            "ref_piece_open": _pose_at_px(tuple(ref_px), "down", OPEN_JAW),
            "ref_piece_hold": _pose_at_px(tuple(ref_px), "down", HOLD_JAW),
        }
        if with_human_profile:
            piece_grasp["human_profile"] = h_det["profile"]

        piano_ref = None
        if with_piano:
            piano_ref = {
                "left": {
                    "key": 1,
                    "pixel": [180.0, 560.0],
                    "up": _pose_at_px((180.0, 560.0), "up", EMPTY_JAW),
                    "down": _pose_at_px((180.0, 560.0), "down", EMPTY_JAW),
                },
                "right": {
                    "key": 8,
                    "pixel": [572.0, 560.0],
                    "up": _pose_at_px((572.0, 560.0), "up", EMPTY_JAW),
                    "down": _pose_at_px((572.0, 560.0), "down", EMPTY_JAW),
                },
            }

        return {
            "kind": "visual_plane_rig",
            "version": 1,
            "workcell": {
                "port": "COM3",
                "internal_limits": [[0, 1023] for _ in range(6)],
                "software_ranges_sha256": self.digest,
            },
            "observe_pose": list(OBSERVE_POSE),
            "resolution": list(RESOLUTION),
            "anchors": anchors,
            "via": {"to_pen": [], "to_board": [], "to_piano": []},
            "pen_grasp": None,
            "piece_grasp": piece_grasp,
            "piano_ref": piano_ref,
        }

    def _assert_plan_safe(self, steps):
        prev = None
        for pt_step in steps:
            _check_pose_bounds(pt_step.name, pt_step.position, self.ranges)
            if prev is not None:
                arm_diff = any(a != b for a, b in zip(prev[:5], pt_step.position[:5], strict=True))
                jaw_diff = prev[5] != pt_step.position[5]
                self.assertFalse(arm_diff and jaw_diff, f"检测到 J1-J5 与 J6 混动: {prev} -> {pt_step.position}")
            prev = pt_step.position

    def test_01_sample_piece_profile_colored_and_dark_paper_ball(self):
        img, _ = _render_piece_scene(
            ("",) * 9,
            robot_tokens=[(320.0, 220.0), (520.0, 220.0)],
            robot_color=(200, 75, 40),
            include_board=False,
        )
        # 在另一侧画一颗深黑木炭色纸团
        _draw_irregular_token(img, (520.0, 220.0), (35, 35, 38), seed=9)
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)

        det_blue = pv.sample_piece_profile(img, (270, 170, 100, 100), blocked)
        self.assertLess(math.hypot(det_blue["center_px"][0] - 320.0, det_blue["center_px"][1] - 220.0), 4.0)
        self.assertGreater(det_blue["profile"]["delta_paper"], 25.0)

        det_dark = pv.sample_piece_profile(img, (470, 170, 100, 100), blocked)
        self.assertLess(math.hypot(det_dark["center_px"][0] - 520.0, det_dark["center_px"][1] - 220.0), 4.0)
        self.assertGreater(det_dark["profile"]["delta_paper"], 50.0)

    def test_02_sample_piece_profile_rejects_low_contrast_white_ball(self):
        img, _ = _render_piece_scene(
            ("",) * 9,
            robot_tokens=[(320.0, 220.0)],
            robot_color=(234, 235, 233),  # 接近白纸背景
            include_board=False,
        )
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "对比度不足|未检测到清晰棋子"):
            pv.sample_piece_profile(img, (270, 170, 100, 100), blocked)

    def test_03_sample_piece_profile_rejects_blocked_roi(self):
        img, _ = _render_piece_scene(("",) * 9, robot_tokens=[(320.0, 220.0)], include_board=False)
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        blocked[170:270, 270:370] = 255
        with self.assertRaisesRegex(ValueError, "遮挡"):
            pv.sample_piece_profile(img, (270, 170, 100, 100), blocked)

    def test_04_locate_robot_pieces_excludes_board_human_and_outside(self):
        r_det, h_det = self._make_base_profiles()
        board = ("X", "O", "", "", "", "", "", "", "")
        img, grid = _render_piece_scene(
            board,
            robot_tokens=[(350.0, 320.0), (1210.0, 300.0)],  # 后者落在工作区之外
            human_tokens=[(250.0, 240.0)],
            include_board=True,
        )
        exclude_quad = [grid[0, 0], grid[0, 3], grid[3, 3], grid[3, 0]]
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        res = pv.locate_robot_pieces(
            img,
            WORKSPACE_QUAD,
            blocked,
            r_det["profile"],
            exclude_quad=exclude_quad,
            human_profile=h_det["profile"],
        )
        self.assertEqual(res["count"], 1)
        self.assertLess(math.hypot(res["center_px"][0] - 350.0, res["center_px"][1] - 320.0), 4.0)

    def test_05_locate_robot_pieces_lighting_shift_adaptation(self):
        r_det, h_det = self._make_base_profiles()
        img, grid = _render_piece_scene(
            ("",) * 9,
            robot_tokens=[(410.0, 280.0)],
            human_tokens=[(260.0, 280.0)],
            light_gain=0.82,
            light_bias=(10, -4, -14),
            include_board=True,
        )
        exclude_quad = [grid[0, 0], grid[0, 3], grid[3, 3], grid[3, 0]]
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        res = pv.locate_robot_pieces(
            img,
            WORKSPACE_QUAD,
            blocked,
            r_det["profile"],
            exclude_quad=exclude_quad,
            human_profile=h_det["profile"],
        )
        self.assertLess(math.hypot(res["center_px"][0] - 410.0, res["center_px"][1] - 280.0), 4.0)

    def test_stock_rejects_shadow_and_clipped_piece_even_with_plausible_area(self):
        # Measured Lab medians from P2. The neutral shadow used to win when
        # fingers/lighting darkened the true red piece.
        profile = dict(lab=[55.,154.,141.], paper_lab=[157.,128.,133.],
                       delta_paper=105.57, area_px=7301., radius_px=48.21, color_tol=48.)
        lab = np.full((720,1280,3), (194,128,130), np.uint8)
        blocked = np.zeros(lab.shape[:2], np.uint8)
        cv2.circle(lab,(660,104),28,(117,129,130),-1)
        cv2.circle(lab,(830,550),47,(112,129,130),-1)
        cv2.circle(lab,(1152,370),52,(42,153,141),-1)
        def detect():
            return pv.locate_robot_pieces(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR),
                                          WORKSPACE_QUAD, blocked, profile)
        with self.assertRaisesRegex(ValueError, "piece_missing"):
            detect()
        cv2.circle(lab,(977,410),48,(35,152,141),-1)
        result = detect()
        self.assertEqual(result["count"],1)
        self.assertLess(math.dist(result["center_px"],(977,410)),1.)
        cv2.circle(lab,(977,410),22,(194,128,130),-1)
        with self.assertRaisesRegex(ValueError, "piece_missing"):
            detect()

    def test_no_motion_if_source_marker_is_rejected(self):
        from contextlib import nullcontext
        self.rig_path.write_text(json.dumps(self._make_piece_rig_dict()),encoding="utf8")
        view = FakePieceView({"board": ("",)*9, "robot_tokens": [(340.,250.)]})
        view.set_piece_markers = Mock()
        bus = FakeBus(list(OBSERVE_POSE))
        with self.assertRaisesRegex(ValueError,"未确认抓取点"):
            pd.run_plane_session(self.rig_path, "COM3", view, self._cancel(),
                lambda msg: "白圈十字" not in msg, lambda *_:None, mode="piece_cell", authorized=True,
                bus_factory=lambda port:nullcontext(bus),
                robot_factory=lambda port:FakeRobot(port,list(OBSERVE_POSE)),save_piece_frames=False)
        self.assertEqual(len(view.set_piece_markers.call_args_list),2)
        self.assertLess(math.dist(view.set_piece_markers.call_args_list[0].args[0],(340,250)),4)
        view.set_piece_markers.assert_called_with()
        self.assertFalse(bus.moves)
        self.assertFalse(bus.enabled)

    def test_06_locate_robot_pieces_rejects_outside_workspace(self):
        r_det, _ = self._make_base_profiles()
        img, _ = _render_piece_scene(
            ("",) * 9,
            robot_tokens=[(90.0, 300.0)],  # x=90 < 140，落在工作区左边界外
            include_board=False,
        )
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "piece_missing"):
            pv.locate_robot_pieces(img, WORKSPACE_QUAD, blocked, r_det["profile"])

    def test_small_scattered_patches_do_not_form_a_piece(self):
        robot, human = self._make_base_profiles()
        board = ("", "O", "X") + ("",) * 6
        img, grid = _render_piece_scene(board, board_angle=0)
        # Together above the foreground threshold, individually below piece size.
        for dx in (38, 83):
            x, y = grid[0, 0].astype(int) + [dx, 50]
            img[y:y+13, x:x+13] = (205, 85, 35)
        marks = pv.read_piece_board(img, grid, np.zeros(img.shape[:2], np.uint8),
                                    robot["profile"], human_profile=human["profile"])
        self.assertEqual(marks, board)

    def test_invalid_camera_progress_preserves_board_and_delivers_error(self):
        from queue import Queue
        from .chess_desk import ChessDesk, Game
        desk = ChessDesk.__new__(ChessDesk)
        desk.root = Mock()
        desk.q, desk.cancel, desk.game = Queue(), Event(), Game()
        desk.has_arm = desk.busy = True
        desk.finished = desk.closing = False
        desk.plane_rig = (None, None, "piece_round")
        desk.refresh = lambda: desk.game.outcome
        desk.q.put(("progress", ("已读取", ("X",) + ("",)*8, None)))
        desk.q.put(("error", "开局需要空棋盘，检测到第 1 格有棋子"))
        desk.poll()
        self.assertTrue(desk.busy)
        self.assertEqual(desk.game.board, DEFAULT.empty)
        desk.poll()
        self.assertTrue(desk.finished)
        self.assertIn("第 1 格", desk.message)
        self.assertEqual(desk.root.after.call_count, 2)

    def test_07_read_piece_board_dual_piece_mode_and_occlusion(self):
        r_det, h_det = self._make_base_profiles()
        board = ("O", "", "X", "", "X", "", "O", "", "")
        img, grid = _render_piece_scene(
            board,
            board_origin=(640.0, 130.0),
            board_angle=7.0,
            light_gain=0.88,
            light_bias=(6, 0, -8),
        )
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        got = pv.read_piece_board(img, grid, blocked, r_det["profile"], human_profile=h_det["profile"])
        self.assertEqual(got, board)

        # 遮挡第 5 格中心区应报 occluded
        cx = int(round(grid[1, 1][0] + 60))
        cy = int(round(grid[1, 1][1] + 60))
        blocked[cy - 20 : cy + 20, cx - 20 : cx + 20] = 255
        with self.assertRaisesRegex(ValueError, "occluded"):
            pv.read_piece_board(img, grid, blocked, r_det["profile"], human_profile=h_det["profile"])

    def test_08_read_piece_board_hybrid_hand_drawn_o_even_with_dark_robot_token(self):
        # 即使己方棋子选深黑纸团，也不应把人手绘空心黑圈 O 误判成实心棋子
        dark_color = (30, 32, 34)
        r_det, _ = self._make_base_profiles(robot_color=dark_color)
        board = ("O", "X", "", "", "O", "X", "", "", "")
        img, grid = _render_piece_scene(
            board,
            robot_color=dark_color,
            human_mode="ink_o",
            board_origin=(660.0, 110.0),
        )
        blocked = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.uint8)
        got = pv.read_piece_board(img, grid, blocked, r_det["profile"], human_profile=None)
        self.assertEqual(got, board)

        # 同一份 robot_profile 也能兼容对方放绿色异色棋子
        board2 = ("X", "O", "", "", "", "O", "", "", "")
        img2, grid2 = _render_piece_scene(
            board2,
            robot_color=dark_color,
            human_color=(55, 175, 45),
            human_mode="token",
            board_origin=(660.0, 110.0),
        )
        got2 = pv.read_piece_board(img2, grid2, blocked, r_det["profile"], human_profile=None)
        self.assertEqual(got2, board2)

    def test_09_piece_grasp_parse_roundtrip_and_summary(self):
        rig_data = self._make_piece_rig_dict(with_human_profile=True, with_piano=False)
        self.rig_path.write_text(json.dumps(rig_data, indent=2), encoding="utf8")
        book = pm.load_visual_plane(self.rig_path, DEFAULT_RANGES)
        self.assertIsNotNone(book.piece_grasp)
        summary = pm.plane_status_summary(book)
        self.assertTrue(summary["has_piece_grasp"])
        self.assertTrue(summary["has_human_piece_profile"])
        self.assertTrue(summary["readiness"]["piece_pick"]["ready"])
        self.assertTrue(summary["readiness"]["piece_cell"]["ready"])
        self.assertTrue(summary["readiness"]["piece_round"]["ready"])

        # 利用 save_piece_grasp 原子覆盖为不带 human_profile 的版本
        pg = rig_data["piece_grasp"]
        pt.save_piece_grasp(
            self.rig_path,
            ref_center_px=pg["ref_center_px"],
            robot_profile=pg["robot_profile"],
            ref_piece_up=pg["ref_piece_up"],
            ref_piece_open=pg["ref_piece_open"],
            ref_piece_hold=pg["ref_piece_hold"],
            human_profile=None,
            ranges_path=DEFAULT_RANGES,
        )
        reloaded = pm.load_visual_plane(self.rig_path, DEFAULT_RANGES)
        self.assertIsNone(reloaded.piece_grasp.human_profile)

        # J1-J5 偏移超过 GRIP_DRIFT 必须拒收
        bad_hold = list(pg["ref_piece_hold"])
        bad_hold[0] += 5
        with self.assertRaisesRegex(ValueError, "偏移超过 2 步"):
            pt.save_piece_grasp(
                self.rig_path,
                ref_center_px=pg["ref_center_px"],
                robot_profile=pg["robot_profile"],
                ref_piece_up=pg["ref_piece_up"],
                ref_piece_open=pg["ref_piece_open"],
                ref_piece_hold=bad_hold,
                ranges_path=DEFAULT_RANGES,
            )

    def test_10_plan_dynamic_piece_move_safety_and_out_of_bounds(self):
        rig_data = self._make_piece_rig_dict()
        book = pm.parse_visual_plane(rig_data, self.ranges, self.digest)
        grid = _grid_points((660.0, 110.0), 130.0)
        target_px = pm.cell_center_from_grid(book, book.mapper, grid, 4, resolution=RESOLUTION)
        piece_det = {"center_px": [330.0, 260.0], "resolution": list(RESOLUTION)}

        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                plan = pm.plan_dynamic_piece_move(
                    book,
                    book.mapper,
                    piece_det,
                    target_px,
                    empty_jaw=EMPTY_JAW,
                    smooth=smooth,
                )
                self._assert_plan_safe(plan["pickup"])
                self._assert_plan_safe(plan["place"])
                self._assert_plan_safe(plan["putback_same"])
                self.assertEqual(plan["place"][-1].position, OBSERVE_POSE)
                self.assertEqual(plan["putback_same"][-1].position, OBSERVE_POSE)
                # 当 OPEN_JAW != EMPTY_JAW 时，首段必须纯 J6 切至 OPEN_JAW（不混动 J1-J5）
                self.assertTrue(plan["pickup"][0].name.startswith("board_view_empty_to_obs_open_jaw"))
                self.assertEqual(plan["pickup"][0].position[:5], OBSERVE_POSE[:5])
                if smooth:
                    self.assertEqual(plan["pickup"][0].position[5], OPEN_JAW)

        # 源棋子超出工作区必须硬拒收
        with self.assertRaisesRegex(ValueError, "workspace_out_of_bounds"):
            pm.plan_dynamic_piece_move(
                book,
                book.mapper,
                {"center_px": [80.0, 260.0], "resolution": list(RESOLUTION)},
                target_px,
                empty_jaw=EMPTY_JAW,
            )
        # 棋盘格角点超出工作区必须硬拒收
        bad_grid = _grid_points((920.0, 110.0), 130.0)
        with self.assertRaisesRegex(ValueError, "workspace_out_of_bounds"):
            pm.cell_center_from_grid(book, book.mapper, bad_grid, 8, resolution=RESOLUTION)

    def test_p2_all_cells_use_local_corner_and_allow_individual_trim(self):
        grid = _grid_points((500.,120.),130.,7)
        for idx in range(9):
            row, col = divmod(idx,3)
            center = grid[row:row+2,col:col+2].mean(axis=(0,1))
            actual = pd.p2_place_target(center,grid,idx,8)
            expected = center + .16*(grid[row,col]-center)
            np.testing.assert_allclose(actual,expected)
        cfg = dict(color="蓝",pick_dy_px=15,shorten_pct=10,place_up_left_pct=[8]*8+[4])
        path = self.rig_path.with_suffix(".p2.json")
        path.write_text(json.dumps(cfg),encoding="utf8")
        self.assertEqual(pd.p2_settings(self.rig_path,"piece_cell9")[1]["place_up_left_pct"][-1],4)
        for invalid in ([8]*8, [8]*8+[13], [True]*9):
            path.write_text(json.dumps(dict(cfg,place_up_left_pct=invalid)),encoding="utf8")
            with self.assertRaises(ValueError):
                pd.p2_settings(self.rig_path,"piece_cell")

    def test_p2_offset_and_shorter_descent_leave_board_and_detection_unchanged(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        det = dict(center_px=[330.,260.], resolution=RESOLUTION)
        def plan(**kw):
            return pm.plan_dynamic_piece_move(book, book.mapper, det, (720.,310.), smooth=True, **kw)
        original = plan()
        shifted = plan(pick_dy_px=10)
        tuned = plan(pick_dy_px=10, shorten_pct=5)
        self.assertEqual(tuned["src_center_px"], det["center_px"])
        self.assertEqual(tuned["pick_px"], [330.,270.])
        self.assertEqual(tuned["place"], shifted["place"])
        self.assertEqual(tuned["dst_hover"], original["dst_hover"])
        self.assertEqual(tuned["src_hover"], shifted["src_hover"])
        self.assertNotEqual(tuned["src_hover"], original["src_hover"])
        self._assert_plan_safe(tuned["pickup"])
        def down(p):
            return next(s.position for s in p["pickup"] if s.name.endswith("to_piece_src_open"))
        self.assertNotEqual(down(tuned), down(shifted))
        self.assertEqual(down(tuned)[5], OPEN_JAW)
        local = plan(pick_dy_px=10,shorten_pct=5,left_j1_trim=-2)
        self.assertEqual(local["dst_hover"],tuned["dst_hover"])
        self.assertEqual(local["src_hover"][0],tuned["src_hover"][0]-2)
        self.assertEqual(down(local)[0],down(tuned)[0]-2)
        self.assertEqual(down(local)[1:],down(tuned)[1:])
        self.assertEqual(len(local["pickup"]),len(tuned["pickup"]))
        for x,trim in ((440.,-1),(640.,0),(920.,0)):
            det["center_px"]=[x,260.]
            self.assertEqual(plan(left_j1_trim=-2)["source_j1_trim"],trim)
        for value in (-5,5,True,1.2):
            with self.assertRaises(ValueError):
                plan(left_j1_trim=value)
        det["center_px"]=[330.,260.]
        for bad in (dict(pick_dy_px=21), dict(shorten_pct=-1), dict(shorten_pct=True)):
            with self.assertRaises(ValueError):
                plan(**bad)
        det["center_px"] = [330.,645.]
        with self.assertRaisesRegex(ValueError, "workspace_out_of_bounds"):
            plan(pick_dy_px=10)

    def test_left_pick_reference(self):
        data = self._make_piece_rig_dict()
        original = pm.parse_visual_plane(data,self.ranges,self.digest)
        def plan(b, x, bias=None, dx=0, y=260., dy=0):
            return pm.plan_dynamic_piece_move(b,b.mapper,dict(center_px=[x,y],resolution=RESOLUTION),
                (720.,310.),smooth=True,pick_dy_px=15,shorten_pct=10,left_j1_trim=-2,left_hover_bias=bias,
                left_pick_dx_px=dx,left_pick_dy_px=dy)
        old = plan(original,300.)
        opened = list(next(s.position for s in old["pickup"] if s.name.endswith("to_piece_src_open")))
        up = list(old["src_hover"])
        opened[3:5] = up[3:5]
        for p in [up,opened]:
            p[0]-=10
        entry = dict(pixel=[300.,260.],up=up,opened=opened)
        data["piece_grasp"]["left"]=entry
        book=pm.parse_visual_plane(data,self.ranges,self.digest)
        self.assertEqual(book.piece_grasp.to_dict()["left"],entry)
        corrected=plan(book,300.)
        self.assertEqual(corrected["src_hover"],tuple(up))
        self.assertIn(tuple(opened),[s.position for s in corrected["pickup"]])
        self.assertEqual(corrected["dst_hover"],old["dst_hover"])
        self.assertEqual(plan(book,900.),plan(original,900.))
        self.assertEqual(plan(book,640.),plan(original,640.))
        self.assertEqual(len(corrected["pickup"]),len(old["pickup"]))
        bias = [2,7,4,3,1]
        compensated = plan(book,300.,bias)
        self.assertEqual(compensated["hover_reference"],tuple(up))
        self.assertEqual(compensated["src_hover"],tuple(a-b for a,b in zip(up,bias+[0])))
        self.assertEqual(len(compensated["pickup"]),len(corrected["pickup"]))
        self.assertEqual([s.name for s,t in zip(compensated["pickup"],corrected["pickup"]) if s!=t],
                         ["obs_open_jaw_to_piece_src_up"])
        for key in ("putback_same","place","dst_hover"):
            self.assertEqual(compensated[key],corrected[key])
        self.assertEqual(plan(book,900.,bias),plan(book,900.))
        self.assertEqual(plan(original,300.,bias),old)
        trial = plan(book,300.,bias,-16)
        farther = plan(book,300.,bias,-16,dy=-20)
        self.assertEqual(farther["left_dy_applied_px"],-20)
        self.assertNotEqual(farther["src_hover"],trial["src_hover"])
        self.assertNotEqual(farther["pickup"][2].position,trial["pickup"][2].position)
        self.assertEqual(farther["dst_hover"],trial["dst_hover"])
        self.assertEqual(plan(book,900.,bias,-16,dy=-20),plan(book,900.,bias))
        self.assertEqual(plan(book,300.,bias,-16,90.,-20),plan(book,300.,bias,0,90.))
        with self.assertRaises(ValueError):
            plan(book,300.,bias,dy=-21)
        self.assertEqual(trial["left_dx_applied_px"],-16)
        self.assertEqual(trial["src_center_px"],compensated["src_center_px"])
        self.assertEqual(trial["dst_hover"],compensated["dst_hover"])
        self.assertNotEqual(trial["src_hover"],compensated["src_hover"])
        self.assertNotEqual(trial["pickup"][2].position,compensated["pickup"][2].position)
        self.assertEqual(len(trial["pickup"]),len(compensated["pickup"]))
        self.assertEqual(plan(book,900.,bias,-16),plan(book,900.,bias))
        self.assertEqual(plan(book,300.,bias,-16,90.),plan(book,300.,bias,0,90.))
        for bad_dx in (21,-21,True):
            with self.assertRaises(ValueError):
                plan(book,300.,bias,bad_dx)
        with self.assertRaisesRegex(ValueError,"workspace_out_of_bounds"):
            plan(book,145.,bias,-16)
        for bad_bias in ([1,2], [True,2,3,4,1], [2,9,4,3,1]):
            with self.assertRaises(ValueError):
                plan(book,300.,bad_bias)
        for bad in (dict(pixel=[900.,260.]),dict(opened=up),dict(up=opened,opened=up),
                    dict(opened=[opened[0]+20,*opened[1:]])):
            data["piece_grasp"]["left"]=dict(entry,**bad)
            with self.assertRaises(ValueError):
                pm.parse_visual_plane(data,self.ranges,self.digest)

    def test_11_execute_piece_pick_and_cell_plus_toctou(self):
        self.enterContext(patch.dict("os.environ", {"JARVIS_PIECE_FRAMES": "1"}))
        rig_data = self._make_piece_rig_dict()
        rig_data["piece_palette"] = {"蓝":rig_data["piece_grasp"]["robot_profile"],
                                     "红":rig_data["piece_grasp"]["human_profile"]}
        self.rig_path.with_suffix(".p2.json").write_text(
            json.dumps(dict(color="红", pick_dy_px=15, shorten_pct=10, cell5_up_left_pct=8)), encoding="utf8")
        self.assertEqual(pd.p2_settings(self.rig_path,"piece_round"), (Choice(), {}))
        self.rig_path.write_text(json.dumps(rig_data, indent=2), encoding="utf8")

        state = {
            "board": ("",) * 9,
            "robot_tokens": [(340.0, 250.0)],
            "human_tokens": [],
        }

        def on_move_cell(pos: dict[int, int]):
            # 当夹爪在第 5 格处重新张开至 OPEN_JAW 时，模拟棋子已落入第 5 格且备选子被取走
            if state["robot_tokens"] and pos[6] == OPEN_JAW and pos[1] <= 535 and 440 <= pos[2] < 470:
                state["board"] = ("", "", "", "", "X", "", "", "", "")
                state["robot_tokens"] = []

        @contextmanager
        def bus_factory(port, *, on_move=None):
            yield FakeBus(list(OBSERVE_POSE), on_move=on_move)

        # 先测 piece_cell 完整闭环（自动落第 5 格并视觉复核 X）
        out = pd.run_plane_session(
            self.rig_path,
            "COM3",
            FakePieceView(state),
            self._cancel(),
            lambda msg: True,
            lambda msg, board, pending: None,
            mode="piece_cell",
            colors=Choice(robot="蓝"),
            authorized=True,
            bus_factory=lambda p: bus_factory(p, on_move=on_move_cell),
            robot_factory=lambda p: FakeRobot(p, list(OBSERVE_POSE)),
        )
        self.assertEqual(out["task"], "plane_piece_cell")
        self.assertEqual(out["cell"], 5)
        self.assertTrue(out["piece_verified"])
        self.assertTrue(out["torque_release_confirmed"])
        sessions = self.rig_path.parent / "sessions"
        evidence = json.loads((sessions / out["evidence_file"]).read_text(encoding="utf8"))
        log = sessions / evidence["log_file"]
        events = [json.loads(s) for s in log.read_text(encoding="utf8").splitlines() if s.strip()]
        verified = next(e for e in events if e["status"] == "piece_located" and e["target_px"])
        correction = next(e for e in events if e["status"] == "p2_pick_trim")
        self.assertEqual(correction["color"], "蓝")
        self.assertAlmostEqual(correction["pick_px"][1] - correction["detected_px"][1], 15)
        self.assertEqual(correction["shorten_pct"], 10)
        self.assertTrue(all(a < b for a,b in zip(correction["place_px"], correction["center_px"])))
        self.assertEqual(verified["target_px"], correction["center_px"])
        close = next(e for e in events if e["status"]=="pending_target"
                     and e["phase"].endswith("to_piece_src_hold"))
        self.assertEqual(close["speed"], 100)
        self.assertEqual(verified["post_check_pose"], list(OBSERVE_POSE))
        self.assertEqual(Path(verified["frame_requested"]).name, verified["frame_requested"])
        saved = pt.load_bgr_image(sessions / verified["frame_requested"])
        self.assertFalse(saved[0, 0].any())
        x, y = np.rint(verified["target_px"]).astype(int)
        self.assertEqual(saved[y, x].tolist(), [255, 255, 0])
        self.assertGreater(events[-1]["piece_frames"]["saved"], 0)

        # 再测 confirm 后待抓棋子发生漂移（> PIECE_TOCTOU_PX）必须中止
        state2 = {"board": ("",) * 9, "robot_tokens": [(340.0, 250.0)], "human_tokens": []}

        def confirm_shift(msg: str) -> bool:
            if "开始取放验收" in msg:
                state2["robot_tokens"] = [(365.0, 250.0)]  # 平移 25 px > 10 px
            return True

        with patch.dict("os.environ", {"JARVIS_PIECE_FRAMES": "0"}), self.assertRaisesRegex(ValueError, "位置发生移动"):
            pd.run_plane_session(
                self.rig_path,
                "COM3",
                FakePieceView(state2),
                self._cancel(),
                confirm_shift,
                lambda msg, board, pending: None,
                mode="piece_pick",
                authorized=True,
                bus_factory=lambda p: bus_factory(p),
                robot_factory=lambda p: FakeRobot(p, list(OBSERVE_POSE)),
            )

        self.assertFalse(list(sessions.glob("plane-piece_pick-*.png")))

    def test_p3_pick_only_and_moved_board_stops_before_pick(self):
        config = self.rig_path.with_suffix(".p3.json")
        config.write_text(json.dumps(dict(pick_dy_px=15,shorten_pct=10,place_up_left_pct=[8]*9)),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"P3"):
            pd.piece_settings(self.rig_path,"piece_round")
        config.write_text(json.dumps(dict(pick_dy_px=15,shorten_pct=10)),encoding="utf8")
        _, trim = pd.piece_settings(self.rig_path,"piece_round")
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        grid = _grid_points((520.,115.),130.)
        before = dict(marks=DEFAULT.empty,grid_px=grid,resolution=RESOLUTION)
        motion, camera = Mock(), Mock()
        camera.read_piece_board.return_value = dict(before,grid_px=grid+[16.,0.])
        with patch.object(pd,"journal"):
            adapter = pd.VisualPlanePieceAdapter(book,motion,camera,(),Event(),Mock(),Mock(),None,
                                                 empty_jaw=EMPTY_JAW,pick_trim=trim)
            with self.assertRaisesRegex(ValueError,"棋盘网格发生移动"):
                adapter.verify_before_move({"center_px":[340.,250.]},planned_board=before)
            camera.locate_robot_piece.assert_not_called()
            motion.follow.assert_not_called()

    @patch.object(pd, "journal")
    @patch.object(pd, "beat_seconds", return_value=0)
    def test_side_piano(self, *_):
        data = self._make_piece_rig_dict(with_piano=True)
        data["piece_view"] = dict(resolution=list(RESOLUTION), actual=list(OBSERVE_POSE))
        data["piano_ref"]["view"] = [OBSERVE_POSE[0]+25, *OBSERVE_POSE[1:]]
        book = pm.parse_visual_plane(data, self.ranges, self.digest)
        for mode, count in (("key1",1), ("piano_win",4), ("missing",0), ("moved",0), ("partial",0),
                            ("right",1), ("front",1), ("center",0), ("mismatch",0),
                            ("full_right",1), ("full_left",1), ("rotated",0)):
            camera, motion = Mock(), Mock(piece_grip=None, low=6.)
            cue = dict(resolution=RESOLUTION, center_px=[160,200], side="left")
            if mode in ("right","front","center","mismatch"):
                data["piano_ref"].pop("view",None)
                book = pm.parse_visual_plane(data, self.ranges, self.digest)
                cue.update(center_px=[1120 if mode in ("right","mismatch") else 640,200],
                           side="front" if mode=="front" else "right")
            if mode in ("full_right","full_left","rotated"):
                row = np.array([[580.54,219.16],[669.55,251.48],[758.65,281.78],[847.25,312.61],
                                [936.93,342.88],[1024.81,371.51],[1114.94,399.31],[1201.88,429.9]])
                if mode=="full_left":
                    row[:,0]=1280-row[:,0]
                cue.update(side="front",center_px=row.mean(axis=0).tolist(),upright_px=row.tolist())
            camera.read_piano_cue.return_value = cue
            camera.read_piano.return_value = dict(resolution=RESOLUTION,
                upright_px=np.linspace(book.piano_ref.left.pixel,book.piano_ref.right.pixel,8).tolist())
            adapter = pd.VisualPlanePieceAdapter(book,motion,camera,(),Event(),lambda msg:True,Mock(),None,
                                                empty_jaw=EMPTY_JAW,physical_ending=True)
            if count:
                out = pd.execute_plane_mode(adapter, "key1" if mode in ("right","front","full_right","full_left") else mode)
                self.assertEqual(len(out["keys"]),count)
                self.assertEqual(motion.follow.call_count,count+(1 if mode=="front" else 3))
                if mode != "front":
                    yaw = motion.follow.call_args_list[1].args[0][0].position[0]
                    self.assertEqual(yaw < OBSERVE_POSE[0],mode in ("right","full_right"))
                else:
                    down = motion.follow.call_args_list[1].args[0][1].position
                    self.assertEqual(down[0],book.piano_ref.left.down[0]-1)
                    self.assertEqual(down[1:],book.piano_ref.left.down[1:])
                self.assertEqual(adapter.location,"board")
            else:
                adapter.location = "board"
                if mode == "missing":
                    camera.read_piano_cue.side_effect = ValueError()
                elif mode == "moved":
                    camera.read_piano_cue.side_effect = [cue,dict(cue,center_px=[200,200])]
                elif mode=="mismatch":
                    camera.read_piano.return_value["upright_px"][0][0]+=30
                elif mode=="rotated":
                    row[0,1]+=10
                    row[-1,1]-=10
                    camera.read_piano_cue.side_effect = [cue,dict(cue,upright_px=row.tolist())]
                else:
                    camera.read_piano.side_effect = ValueError()
                with self.assertRaises(ValueError):
                    adapter.play_ending("X")
                self.assertEqual(motion.follow.call_count,int(mode in ("partial","mismatch")))

    def test_ending_selection_and_uncalibrated_piano_guard(self):
        data = self._make_piece_rig_dict(with_piano=False)
        self.rig_path.write_text(json.dumps(data),encoding="utf8")
        bus = Mock()
        with self.assertRaisesRegex(ValueError,"琴高参考"):
            pd.run_plane_session(self.rig_path,"COM3",Mock(),Event(),Mock(),Mock(),
                                 mode="piece_round",authorized=True,physical_ending=True,bus_factory=bus,ranges_path=DEFAULT_RANGES)
        bus.assert_not_called()
        book = pm.parse_visual_plane(self._make_piece_rig_dict(with_piano=True),self.ranges,self.digest)
        for result,keys in (("X",[1,3,5,8]),("O",[5,3,2,1]),("draw",[1,3,2,1])):
            camera,motion = Mock(),Mock()
            with patch.object(pd,"journal"):
                adapter = pd.VisualPlanePieceAdapter(book,motion,camera,(),Event(),Mock(),Mock(),None,
                             empty_jaw=EMPTY_JAW,physical_ending=False,synth_perform_fn=lambda score,*a,**kw:score.keys)
                out = adapter.play_ending(result)
            self.assertEqual(out["ending_mode"],"computer_audio")
            self.assertEqual(out["keys"],keys)
            camera.read_piano.assert_not_called()
            motion.follow.assert_not_called()

    def test_12_execute_piece_round_computer_audio_and_physical_piano(self):
        self.rig_path.with_suffix(".p3.json").write_text(
            json.dumps(dict(pick_dy_px=15, shorten_pct=10)), encoding="utf8")
        self.rig_path.with_suffix(".p2.json").write_text(
            json.dumps(dict(color="红",pick_dy_px=0,shorten_pct=0,place_up_left_pct=[8]*9)), encoding="utf8")
        # 1) 无 piano_ref 时，棋子对局终局自动回退电脑音频播放
        rig_no_piano = self._make_piece_rig_dict(with_human_profile=False, with_piano=False)
        self.rig_path.write_text(json.dumps(rig_no_piano, indent=2), encoding="utf8")

        state = {
            "board": ("",) * 9,
            "robot_tokens": [(260.0, 200.0), (260.0, 320.0), (260.0, 440.0), (390.0, 200.0)],
            "human_mode": "ink_o",
        }
        human_seq = iter([1, 3, 7])
        pending_ai_cell = {"cell": None, "picked": False}

        def on_move_round(pos: dict[int, int]):
            if pending_ai_cell["cell"] is not None:
                if pos[6] == HOLD_JAW:
                    pending_ai_cell["picked"] = True
                elif pending_ai_cell["picked"] and pos[6] == OPEN_JAW:
                    idx = pending_ai_cell["cell"]
                    b = list(state["board"])
                    if b[idx] == "":
                        b[idx] = "X"
                        state["board"] = tuple(b)
                        if state["robot_tokens"]:
                            state["robot_tokens"] = state["robot_tokens"][1:]
                    pending_ai_cell["cell"] = None
                    pending_ai_cell["picked"] = False

        @contextmanager
        def bus_factory(port):
            yield FakeBus(list(OBSERVE_POSE), on_move=on_move_round)

        def notify(msg, board, pending):
            if pending is not None and pending != pending_ai_cell["cell"]:
                pending_ai_cell["cell"] = pending
                pending_ai_cell["picked"] = False

        def confirm(msg: str) -> bool:
            if "请在棋盘放一颗对方棋子或画 O" in msg:
                idx = next(human_seq)
                b = list(state["board"])
                b[idx] = "O"
                state["board"] = tuple(b)
            return True

        synth_calls = []

        def fake_synth(score, cancel, *, microphone, on_start):
            on_start()
            synth_calls.append(score.name)
            return tuple(score.keys)

        res = pd.run_plane_session(
            self.rig_path,
            "COM3",
            FakePieceView(state),
            self._cancel(),
            confirm,
            notify,
            mode="piece_round",
            authorized=True,
            bus_factory=bus_factory,
            robot_factory=lambda p: FakeRobot(p, list(OBSERVE_POSE)),
            synth_perform_fn=fake_synth,
        )
        self.assertEqual(res["task"], "plane_piece_round")
        sessions = self.rig_path.parent / "sessions"
        evidence = json.loads((sessions / res["evidence_file"]).read_text(encoding="utf8"))
        rows = [json.loads(s) for s in (sessions / evidence["log_file"]).read_text(encoding="utf8").splitlines()]
        trims = [r for r in rows if r["status"]=="p3_pick_trim"]
        self.assertEqual(len(trims), len(res["verified_cells"]))
        self.assertGreater(len(trims), 1)
        for r in trims:
            self.assertAlmostEqual(r["pick_px"][1]-r["detected_px"][1],15)
            self.assertEqual(r["shorten_pct"],10)
            self.assertEqual(r["place_px"],r["center_px"])
        speeds = [r["speed"] for r in rows if r["status"]=="pending_target"
                  and r["phase"].endswith("to_piece_src_hold")]
        self.assertEqual(speeds,[100]*len(trims))
        self.assertEqual(res["result"], "X")
        self.assertEqual(res["ending_mode"], "computer_audio")
        self.assertEqual(res["swept_cells"], [])
        self.assertEqual(len(synth_calls), 1)
        self.assertTrue(res["torque_release_confirmed"])

        # 2) 有 piano_ref 时，棋子对局终局走物理机械臂弹琴
        rig_with_piano = self._make_piece_rig_dict(with_human_profile=True, with_piano=True)
        rig_with_piano["piece_palette"] = {
            "蓝": rig_with_piano["piece_grasp"]["robot_profile"],
            "红": rig_with_piano["piece_grasp"]["human_profile"],
        }
        self.rig_path.write_text(json.dumps(rig_with_piano, indent=2), encoding="utf8")
        state_p = {
            "board": ("",) * 9,
            "robot_tokens": [(260.0, 200.0), (260.0, 320.0), (260.0, 440.0)],
            "human_mode": "token",
            "include_piano": True,
        }
        human_seq_p = iter([1, 3, 7])
        pending_p = {"cell": None, "picked": False}

        def on_move_round_p(pos: dict[int, int]):
            if pending_p["cell"] is not None:
                if pos[6] == HOLD_JAW:
                    pending_p["picked"] = True
                elif pending_p["picked"] and pos[6] == OPEN_JAW:
                    idx = pending_p["cell"]
                    b = list(state_p["board"])
                    if b[idx] == "":
                        b[idx] = "X"
                        state_p["board"] = tuple(b)
                        if state_p["robot_tokens"]:
                            state_p["robot_tokens"] = state_p["robot_tokens"][1:]
                    pending_p["cell"] = None
                    pending_p["picked"] = False

        @contextmanager
        def bus_factory_p(port):
            yield FakeBus(list(OBSERVE_POSE), on_move=on_move_round_p)

        def confirm_p(msg: str) -> bool:
            if "请在棋盘放一颗红色棋子" in msg:
                idx = next(human_seq_p)
                b = list(state_p["board"])
                b[idx] = "O"
                state_p["board"] = tuple(b)
            return True

        def notify_p(msg, board, pending):
            if msg.startswith("胜利划线 "):
                # 划线开始后纸面棋子被扫走，终局和琴键仍然有效。
                state_p["board"] = ("",) * 9
            if pending is not None and pending != pending_p["cell"]:
                pending_p["cell"] = pending
                pending_p["picked"] = False

        res_p = pd.run_plane_session(
            self.rig_path,
            "COM3",
            FakePieceView(state_p),
            self._cancel(),
            confirm_p,
            notify_p,
            mode="piece_round",
            authorized=True,
            bus_factory=bus_factory_p,
            colors=parse_choice("我用红色，你用蓝色"),
            victory_sweep=True,
            robot_factory=lambda p: FakeRobot(p, list(OBSERVE_POSE)),
        )
        self.assertEqual(res_p["ending_mode"], "physical_piano")
        self.assertEqual(state_p["board"], DEFAULT.empty)
        self.assertEqual(res_p["result"], "X")
        self.assertEqual(res_p["swept_cells"], res_p["winning_line"])
        self.assertEqual(len(res_p["swept_cells"]), 3)
        self.assertEqual(res_p["colors"], {"robot":"蓝", "human":"红"})
        self.assertEqual([r["expected_key"] for r in res_p["piano_records"]], [1, 3, 5, 8])
        self.assertTrue(res_p["torque_release_confirmed"])

    def test_13_cli_dry_run_piece_modes(self):
        rig_data = self._make_piece_rig_dict()
        self.rig_path.write_text(json.dumps(rig_data, indent=2), encoding="utf8")
        for m in ("piece_pick", "piece_cell", "piece_round"):
            with self.subTest(mode=m):
                rc = pt.main(["--rig", str(self.rig_path), "--dry-run", m])
                self.assertEqual(rc, 0)
        rc_status = pt.main(["--rig", str(self.rig_path), "--status"])
        self.assertEqual(rc_status, 0)

        # ChessDesk 标题/按钮检查不报错
        root_mock = chess_desk
        self.assertEqual(pm.normalize_plane_mode("piece_round"), "piece_round")
        self.assertIsNotNone(root_mock)

    def test_14_voice_roles_and_rejection(self):
        hearing = Mock()
        hearing.recognize.return_value = "我 用 红 色，你 用 蓝 色 当 棋子。"
        self.assertEqual(listen_choice(Event(), hearing), Choice("蓝", "红"))
        self.assertEqual(parse_choice("机械臂用绿色我用紫色"), Choice("绿", "紫"))
        self.assertEqual(parse_choice("你用橘色"), Choice("橙"))
        self.assertEqual(parse_choice("蓝色"), Choice("蓝"))
        self.assertEqual(parse_choice("我用黄色"), Choice("", "黄"))
        for bad in ("我用红色，你用红色", "粉色粉色", "红色蓝色绿色黄色", "你不要用蓝色", "用蓝色并启动", "你用红色你用蓝色", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_choice(bad)
        cancel = Event()
        cancel.set()
        with self.assertRaises(chess_desk.Cancelled):
            listen_choice(cancel, hearing)

    def test_two_spoken_colors_in_display_order(self):
        hearing = Mock()
        for phrase in ("粉色绿色", "粉 色 绿 色", "粉色，绿色", "粉色和绿色", "粉绿"):
            with self.subTest(phrase=phrase):
                hearing.recognize.return_value=phrase
                self.assertEqual(listen_choice(Event(), hearing), Choice(robot="绿",human="粉"))
        self.assertEqual(parse_choice("绿色粉色"),Choice("粉","绿"))
        self.assertEqual(parse_choice("你用粉色我用绿色"),Choice("粉","绿"))
        self.assertEqual(parse_choice("红色蓝色"),Choice("蓝","红"))
        with self.assertRaises(ValueError):
            parse_choice("粉丝绿色")
        hearing.recognize.return_value="粉丝绿色并启动"
        with self.assertRaisesRegex(ValueError,"听到“绿色”"):
            listen_choice(Event(),hearing)

    def test_15_color_bank_switches_vision_without_touching_poses(self):
        data = self._make_piece_rig_dict()
        self.rig_path.write_text(json.dumps(data), encoding="utf8")
        ref = data["piece_grasp"]
        pt.save_piece_color(self.rig_path, "蓝", ref["robot_profile"], RESOLUTION)
        book = pt.save_piece_color(self.rig_path, "红", ref["human_profile"], RESOLUTION)
        swapped = apply_choice(book, parse_choice("你用红色我用蓝色"))
        self.assertEqual(swapped.piece_grasp.robot_profile, book.piece_grasp.human_profile)
        self.assertEqual(swapped.piece_grasp.ref_piece_hold, book.piece_grasp.ref_piece_hold)
        self.assertEqual(swapped.piece_grasp.human_profile, book.piece_grasp.robot_profile)
        self.assertIsNone(apply_choice(book, Choice("蓝")).piece_grasp.human_profile)
        self.assertEqual(pm.load_visual_plane(self.rig_path).piece_grasp, book.piece_grasp)
        with self.assertRaisesRegex(ValueError, "还没采集"):
            apply_choice(book, Choice("紫"))
        with self.assertRaisesRegex(ValueError, "颜色过近"):
            apply_choice(book, Choice("", "蓝"))
        with self.assertRaises(ValueError):
            pt.save_piece_color(self.rig_path, "紫", ref["human_profile"], (640,480))

    def test_three_color_commands(self):
        expected = Choice("粉", "", ("绿","蓝"))
        hearing = Mock()
        for text in ("粉色绿色蓝色","粉绿蓝黄","红色和蓝色和绿色","用红黄绿"):
            hearing.recognize.return_value=text
            with self.assertRaises(AmbiguousColors):
                listen_choice(Event(),hearing)
        for text in ("你用粉色绿色蓝色","机械臂用粉、绿和蓝","JARVIS用粉绿蓝当棋子"):
            with self.subTest(text=text):
                self.assertEqual(parse_choice(text), expected)
        self.assertEqual(parse_choice("我用红色你用粉色绿色蓝色"),Choice("粉","红",("绿","蓝")))
        self.assertEqual(parse_choice("你用粉色和绿色我用蓝色"),Choice("粉","蓝",("绿",)))
        for bad in ("你用粉绿粉","我用红你用粉绿红","我用粉绿你用黄绿","你用粉绿蓝并启动"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_choice(bad)

    def test_both_teams_are_explicit_and_can_be_spoken_separately(self):
        expected=Choice.teams("红黄紫","粉绿蓝")
        for text in ("我用红黄紫，你用粉绿蓝","你用粉色、绿色和蓝色，我用红色黄色紫色",
                     "我红黄紫你粉绿蓝","机械臂用粉绿蓝，我用红黄紫"):
            self.assertEqual(parse_choice(text),expected)
        self.assertEqual(parse_choice("我用红黄紫").update(parse_choice("你用粉绿蓝")),expected)
        self.assertEqual(expected.update(parse_choice("我用黑青")).robot_colors,("粉","绿","蓝"))
        self.assertEqual(parse_choice("你用粉绿蓝黑我用红橙黄紫"),Choice.teams("红橙黄紫","粉绿蓝黑"))
        self.assertEqual(parse_choice("你用粉色绿色"),Choice.teams("","粉绿"))
        self.assertEqual(parse_choice("我用粉色绿色"),Choice.teams("粉绿",""))
        with self.assertRaises(ValueError):
            expected.update(parse_choice("你用红色"))

    def _multicolor_rig(self):
        data = self._make_piece_rig_dict()
        palette = {"粉":(200,100,255), "绿":(85,184,40), "蓝":(205,85,35)}
        data["piece_palette"] = {name:self._make_base_profiles(color)[0]["profile"]
                                 for name,color in palette.items()}
        data["piece_palette"]["红"] = data["piece_grasp"]["human_profile"]
        self.rig_path.write_text(json.dumps(data),encoding="utf8")
        return palette, pm.load_visual_plane(self.rig_path)

    def test_multicolor_stock_and_recheck(self):
        palette, book = self._multicolor_rig()
        choice = parse_choice("我用红你用粉绿蓝")
        with self.assertRaisesRegex(ValueError,"还没采集"):
            apply_choice(book,parse_choice("你用粉绿紫"))
        camera = Mock()
        adapter = pd.VisualPlanePieceAdapter(apply_choice(book,choice),Mock(),camera,(),Event(),
            lambda _:True,Mock(),None,empty_jaw=EMPTY_JAW,colors=choice)
        stock={(260,200):palette["绿"],(260,320):palette["蓝"],(260,440):(10,220,230)}
        img,_=_render_piece_scene(pd.EMPTY,robot_tokens=list(stock),stock_colors=stock,
                                  include_board=False,human_tokens=[(400,300)])
        det=pv.locate_robot_pieces(img,WORKSPACE_QUAD,np.zeros(img.shape[:2],np.uint8),
                                   adapter.profiles,human_profile=adapter.piece_grasp.human_profile)
        self.assertEqual([c["color_index"] for c in det["candidates"]],[1,2])
        empty,_=_render_piece_scene(pd.EMPTY,include_board=False,human_tokens=[(400,300)])
        with self.assertRaisesRegex(ValueError,"piece_missing"):
            pv.locate_robot_pieces(empty,WORKSPACE_QUAD,np.zeros(empty.shape[:2],np.uint8),
                                   adapter.profiles,human_profile=adapter.piece_grasp.human_profile)
        with patch.object(pd,"journal"):
            camera.locate_robot_piece.return_value=dict(det,color_index=2)
            with self.assertRaisesRegex(ValueError,"颜色改变"):
                adapter.verify_before_move(det)
            adapter.expected_colors[4]=1
            camera.read_piece_board.return_value={"marks":("","","","","X","","","",""),
                                                   "color_indices":(-1,-1,-1,-1,2,-1,-1,-1,-1)}
            with self.assertRaisesRegex(ValueError,"未确认预期"):
                adapter.read_board()

    def test_three_color_full_round(self):
        self._play_round(DEFAULT, [(0,"黄"),(1,"黑"),(3,"红")], [3,5,7])

    def test_five_by_five_four_in_a_row(self):
        self._play_round(Rules(5,4), [(0,"黄"),(1,"黑"),(5,"红"),(6,"黄")], [3,8,13,18])

    def _play_round(self, config, moves, winning):
        palette, book = self._multicolor_rig()
        data=json.loads(self.rig_path.read_text(encoding="utf8"))
        player={"红":(45,55,210),"黄":(20,190,240),"黑":(28,30,28)}
        for name,bgr in player.items():
            data["piece_palette"][name]=self._make_base_profiles(human_color=bgr)[1]["profile"]
        self.rig_path.write_text(json.dumps(data),encoding="utf8")
        stock={(260,200):palette["蓝"],(260,320):palette["粉"],(260,440):palette["绿"]}
        if len(moves)>3:
            stock[(400,320)]=palette["粉"]
        state={"board":config.empty,"cell_size":405/config.n,"robot_tokens":list(stock),
               "stock_colors":stock,"cell_colors":{}}
        human=iter(moves)
        selected=None
        target=None
        def confirm(msg):
            if "请在棋盘放一颗红色、黄色、黑色棋子" in msg:
                b=list(state["board"])
                cell, name=next(human)
                b[cell]="O"
                state["cell_colors"][cell]=player[name]
                state["board"]=tuple(b)
            return True
        def notify(msg,board,pending):
            nonlocal target
            target=pending
        def move(pos):
            nonlocal selected
            if target is None:
                return
            if pos[6]==HOLD_JAW and selected is None:
                arm=np.array([pos[j] for j in range(1,6)])
                def distance(pt):
                    return np.linalg.norm(book.mapper.predict_raw_arm(pt,"down")-arm)
                selected=min(state["robot_tokens"],key=distance)
                self.assertLess(distance(selected),5)
            elif pos[6]==OPEN_JAW and selected is not None:
                state["robot_tokens"].remove(selected)
                state["cell_colors"][target]=stock[selected]
                b=list(state["board"])
                b[target]="X"
                state["board"]=tuple(b)
                selected=None
        @contextmanager
        def bus(port):
            yield FakeBus(list(OBSERVE_POSE),on_move=move)
        frames=[]
        result=pd.run_plane_session(self.rig_path,"COM3",FakePieceView(state),self._cancel(),confirm,notify,
            mode="piece_round",authorized=True,bus_factory=bus,
            robot_factory=lambda p: FakeRobot(p,list(OBSERVE_POSE)),
            colors=parse_choice("我用红黄黑你用粉绿蓝"),victory_sweep=True,notify_colors=frames.append,config=config,
            synth_perform_fn=lambda score,*a,**kw:score.keys)
        self.assertEqual((result["n"],result["k"]),(config.n,config.k))
        placed=list("粉绿蓝粉"[:len(moves)])
        self.assertEqual(result["placed_colors"],placed)
        self.assertEqual(result["colors"]["robot"],["粉","绿","蓝"])
        self.assertEqual(result["human_cells"],{str(i+1):c for i,c in moves})
        robot=[4,2,6] if config==DEFAULT else [12,2,7,17]
        self.assertEqual(frames[-1],dict(moves) | dict(zip(robot,placed)))
        self.assertEqual(result["winning_line"],winning)
        self.assertEqual(result["swept_cells"],winning)
        self.assertTrue(result["torque_release_confirmed"])

    def test_16_sweep_all_eight_lines(self):
        from itertools import combinations
        from .chess_music import rules
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        grid = _grid_points((520., 115.), 130., 5.)
        for line in rules.LINES:
            other = next(c for c in combinations(range(9),3)
                         if not set(c).intersection(line) and c not in rules.LINES)
            board = tuple("X" if i in line else "O" if i in other else "" for i in range(9))
            reading = dict(marks=board, grid_px=grid, resolution=RESOLUTION)
            cells, steps = pm.plan_victory_sweep(book, reading, EMPTY_JAW)
            self.assertEqual(cells, tuple(i+1 for i in line))
            self._assert_plan_safe(steps)
            self.assertEqual(steps[-1].position, OBSERVE_POSE)
            self.assertTrue(all(step.position[5] == EMPTY_JAW for step in steps))
            pg = book.piece_grasp
            calibration = pg.ref_piece_up[:5] - book.mapper.predict_raw_arm(pg.ref_center_px, "up")
            for k, idx in enumerate(line):
                px = pm.cell_center_from_grid(book, book.mapper, grid, idx)
                expected = book.mapper.predict_raw_arm(px, "up") + calibration
                np.testing.assert_allclose(steps[4*k].position[:5], expected, rtol=0, atol=.5)

    def test_17_sweep_rejects_non_win_and_outside(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        grid = _grid_points((520., 115.), 130.)
        for state in (".........", "OOOXX....", "XOXOXOOXO"):
            marks = tuple("" if c == "." else c for c in state)
            with self.assertRaises(ValueError):
                pm.plan_victory_sweep(book, dict(marks=marks, grid_px=grid, resolution=RESOLUTION), EMPTY_JAW)
        marks = ("X","X","X","O","O","","O","","")
        with self.assertRaises(ValueError):
            pm.plan_victory_sweep(book, dict(marks=marks, grid_px=grid+900, resolution=RESOLUTION), EMPTY_JAW)

    def test_sweep_audio_uses_confirmed_board_without_camera_recheck(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(with_piano=False), self.ranges, self.digest)
        marks = ("X","X","X","O","O","","O","","")
        reading = dict(marks=marks, grid_px=_grid_points((520., 115.), 130.), resolution=RESOLUTION)
        motion, camera, synth = Mock(), Mock(), Mock(return_value=(1, 3, 5, 8))
        camera.read_piece_board.side_effect = [reading, AssertionError("划线后不得再读棋盘")]
        motion.stationary.return_value = (530,426,712,801,270,388)
        with patch.object(pd, "journal"):
            adapter = pd.VisualPlanePieceAdapter(book,motion,camera,(),Event(),lambda msg:True,
                                                 Mock(),None,empty_jaw=EMPTY_JAW,synth_perform_fn=synth)
            adapter.location,adapter.board_snapshot,adapter.latest_board = "board",marks,reading
            self.assertEqual(adapter.trace_win(marks), [1,2,3])
            self.assertEqual(adapter.play_ending("X")["ending_mode"], "computer_audio")
            camera.read_piece_board.assert_called_once()
            motion.trim_observe_pose.assert_not_called()
            synth.assert_called_once()

    def test_18_drift_or_cancel_prevents_sweep(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        grid = _grid_points((520., 115.), 130.)
        marks = ("X","X","X","O","O","","O","","")
        before = dict(marks=marks, grid_px=grid, resolution=RESOLUTION)
        for accepted in (False, True):
            motion, camera = Mock(), Mock()
            camera.read_piece_board.return_value = dict(before, grid_px=grid + 12)
            with patch.object(pd, "journal"):
                adapter = pd.VisualPlanePieceAdapter(book,motion,camera,(),Event(),lambda msg:accepted,
                                                     Mock(),None,empty_jaw=EMPTY_JAW)
                adapter.location,adapter.board_snapshot,adapter.latest_board = "board",marks,before
                with self.assertRaisesRegex(ValueError, "位置改变" if accepted else "未确认"):
                    adapter.trace_win(marks)
                motion.follow.assert_not_called()

    def test_p2_picker_uses_palette_and_locks_during_motion(self):
        data = self._make_piece_rig_dict()
        data["piece_palette"] = {"蓝":data["piece_grasp"]["robot_profile"],
                                 "红":data["piece_grasp"]["human_profile"]}
        self.rig_path.write_text(json.dumps(data), encoding="utf8")
        self.rig_path.with_suffix(".p2.json").write_text(
            json.dumps(dict(color="蓝",pick_dy_px=10,shorten_pct=5)), encoding="utf8")
        root = chess_desk.tk.Tk()
        root.withdraw()
        desk = chess_desk.ChessDesk(root,plane_rig=(self.rig_path,"DRY","piece_cell",False,False))
        self.addCleanup(gc.collect)
        self.addCleanup(desk.close)
        self.assertEqual(desk.colors.robot,"蓝")
        desk.p2_picker.set("红")
        desk.p2_picker.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual(desk.colors.robot,"红")
        desk.p2_cell.current(9)
        desk.p2_cell.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual(desk.plane_rig[2],"piece_cell9")
        with patch.object(pd,"run_plane_session") as run:
            desk.play_physical(Event())
            self.assertEqual(run.call_args.kwargs["mode"],"piece_cell9")
        desk.busy=True
        desk.refresh()
        self.assertTrue(desk.p2_cell.instate(["disabled"]))
        self.assertTrue(desk.p2_picker.instate(["disabled"]))
        desk.busy=False
        desk._new()
        self.assertEqual(desk.colors.robot,"红")
        self.assertTrue(desk.p2_picker.instate(["readonly"]))
        self.assertEqual(desk.p2_cell.current(),9)
        desk.p2_cell.current(0)
        desk.p2_cell.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual(desk.plane_rig[2],"piece_cell")

    def _screen(self):
        root = chess_desk.tk.Tk()
        root.withdraw()
        desk = chess_desk.ChessDesk(root, piece_demo=True)
        # Tk 对象的循环引用须在主线程回收，避免后续假相机线程触发 Tk 析构。
        self.addCleanup(gc.collect)
        self.addCleanup(desk.close)
        return root, desk

    def test_failed_voice_preserves_pink_green_and_only_demo_can_continue(self):
        from types import SimpleNamespace
        from time import sleep
        root, desk = self._screen()
        desk.color_text.set("粉色绿色")
        desk.apply_text()
        self.assertIn("粉",desk.players[0].cget("text"))
        self.assertIn("绿",desk.players[1].cget("text"))
        with patch.object(chess_desk, "listen_choice", side_effect=ValueError("请重试")):
            desk.listen()
            deadline = monotonic()+2
            while desk.busy and monotonic()<deadline:
                root.update()
                sleep(.01)
        self.assertTrue(desk.color_error)
        self.assertEqual(desk.colors, Choice("绿","粉"))
        with patch.object(desk,"piece_demo",False):
            self.assertFalse(desk.ready_colors())
        x,y,d = desk.geometry
        with patch.object(desk,"after_move"):
            desk.click(SimpleNamespace(x=x+d/2,y=y+d/2))
        self.assertEqual(desk.game.moves,[0])
        self.assertFalse(desk.color_error)

    def test_physical_desk_passes_rules_without_opening_devices(self):
        self._multicolor_rig()
        root = chess_desk.tk.Tk()
        root.withdraw()
        desk = chess_desk.ChessDesk(root, FakePieceView({"board":pd.EMPTY}),
                                  plane_rig=(self.rig_path,"COM3","piece_round",False,False))
        self.addCleanup(gc.collect)
        self.addCleanup(desk.close)
        desk.color_text.set("五乘五，四子连胜，我用红色，你用粉绿蓝")
        desk.apply_text()
        self.assertEqual(desk.config,Rules(5,4))
        desk.color_text.set("六乘六，我用黄色")
        desk.apply_text()
        self.assertTrue(desk.color_error)
        self.assertFalse(desk.ready_colors())
        self.assertEqual(desk.config,Rules(5,4))
        desk.color_text.set("四子连胜")
        desk.apply_text()
        with patch.object(pd,"run_plane_session") as session:
            desk.play_physical(Event())
            self.assertEqual(session.call_args.kwargs["config"],Rules(5,4))
            self.assertEqual(session.call_args.kwargs["colors"],Choice.teams("红","粉绿蓝"))

    def test_setup_screen_and_last_cell(self):
        from types import SimpleNamespace
        root, desk = self._screen()
        desk.color_text.set("五乘五，四子连胜，我用红黄紫，你用粉绿蓝")
        desk.apply_text()
        root.update_idletasks()
        self.assertEqual(desk.config, Rules(5,4))
        self.assertEqual(desk.win_box.get(),"4")
        self.assertEqual(len(desk.game.board),25)
        self.assertEqual(desk.colors,Choice.teams("红黄紫","粉绿蓝"))
        for text in ("四乘四，五子连胜，粉色绿色","六乘六，我用红色你用红色","四乘四，红黄蓝"):
            desk.color_text.set(text)
            desk.apply_text()
            self.assertEqual(desk.config,Rules(5,4))
            self.assertEqual(desk.colors,Choice.teams("红黄紫","粉绿蓝"))
        desk.change_rule(k=3)
        self.assertEqual(desk.config,Rules(5,3))
        desk.choose_next("紫")
        desk.draw()
        x,y,d=desk.geometry
        with patch.object(desk,"after_move",side_effect=desk.refresh):
            desk.click(SimpleNamespace(x=x+4.5*d,y=y+4.5*d))
        self.assertEqual(desk.cell_colors[24],"紫")
        self.assertEqual(desk.game.moves,[24])
        self.assertTrue(desk.size_box.instate(["disabled"]))
        desk.change_rule(n=3)
        self.assertEqual(desk.config,Rules(5,3))
        desk._new()
        self.assertEqual(len(desk.game.board),25)
        desk.reset_colors()
        self.assertEqual(desk.config,DEFAULT)
        self.assertEqual(desk.game.board,DEFAULT.empty)

    def test_19_screen_voice_and_win(self):
        from types import SimpleNamespace
        from time import sleep
        root, desk = self._screen()
        def settle(seconds=0):
            start = monotonic()
            while (desk.busy or monotonic()-start < seconds) and monotonic()-start < 4:
                root.update()
                sleep(.01)
            self.assertFalse(desk.busy)

        with patch.object(chess_desk,"listen_choice",side_effect=[
                parse_choice("我用红黄紫"),parse_choice("你用粉绿蓝"),AmbiguousColors()]), \
                patch.object(chess_desk,"perform",side_effect=lambda score,*a,**kw:score.keys), \
                patch.object(chess_desk,"PROJECT",self.tmp_root):
            desk.listen()
            settle()
            desk.listen()
            settle()
            self.assertEqual(desk.colors.human_colors,("红","黄","紫"))
            self.assertEqual(desk.colors.robot_colors,("粉","绿","蓝"))
            before=(desk.colors,desk.message,desk.color_error)
            desk.listen()
            settle()
            self.assertEqual((desk.colors,desk.message,desk.color_error),before)
            for cell,name in zip((1,2,4),("紫","黄","红")):
                desk.next_buttons[name].invoke()
                x,y,d=desk.geometry
                desk.click(SimpleNamespace(x=x+((cell-1)%3+.5)*d,y=y+((cell-1)//3+.5)*d))
                settle()
                self.assertEqual(desk.color_entry.cget("state"), "disabled")
            settle(.6)
            self.assertEqual(desk.game.outcome[0],"X")
            self.assertEqual(tuple(i+1 for i in desk.game.outcome[1]),(3,5,7))
            self.assertEqual(len(desk.board.find_withtag("victory")),2)
            self.assertEqual(desk.cell_colors,{4:"粉",2:"绿",6:"蓝",0:"紫",1:"黄",3:"红"})
            for i,name in desk.cell_colors.items():
                attr="fill" if desk.game.board[i]=="X" else "outline"
                self.assertEqual(desk.board.itemcget(f"piece_{i}", attr),chess_desk.COLORS[name])
            desk._new()
            self.assertFalse(desk.cell_colors)
            self.assertFalse(desk.board.find_withtag("victory"))
            self.assertEqual(desk.color_entry.cget("state"), "normal")

    def test_20_open_only_at_full_up_without_descending(self):
        rig_data = self._make_piece_rig_dict()
        book = pm.parse_visual_plane(rig_data, self.ranges, self.digest)
        grid = _grid_points((660.0, 110.0), 130.0)
        target_px = pm.cell_center_from_grid(book, book.mapper, grid, 4, resolution=RESOLUTION)
        piece_det = {"center_px": [330.0, 260.0], "resolution": list(RESOLUTION)}

        plan = pm.plan_dynamic_piece_move(
            book,
            book.mapper,
            piece_det,
            target_px,
            empty_jaw=EMPTY_JAW,
            smooth=True,
        )
        by_name = {pt.name: pt.position for pt in plan["place"]}
        dst_up_arm = by_name["piece_src_up_hold_to_piece_dst_up_hold"][:5]
        released = by_name["piece_dst_up_hold_to_piece_dst_up_open"]
        self.assertEqual(released, dst_up_arm + (OPEN_JAW,))
        self.assertEqual(plan["dst_hover"], dst_up_arm + (HOLD_JAW,))
        self.assertEqual(plan["place"][1].position, released)
        self.assertEqual(plan["putback_same"][0].position, plan["src_hover"])
        pg = book.piece_grasp
        delta_up = np.array(pg.ref_piece_up[:5], dtype=np.float64) - book.mapper.predict_raw_arm(pg.ref_center_px, "up")
        delta_dn = np.array(pg.ref_piece_open[:5], dtype=np.float64) - book.mapper.predict_raw_arm(pg.ref_center_px, "down")
        raw_up = tuple(int(round(float(x))) for x in (book.mapper.predict_raw_arm(target_px, "up") + delta_up))
        raw_dn = tuple(int(round(float(x))) for x in (book.mapper.predict_raw_arm(target_px, "down") + delta_dn))
        self.assertEqual(dst_up_arm, raw_up)
        self.assertNotIn(raw_dn, [p.position[:5] for p in plan["place"]])

    def test_evidence_writer_drops_when_busy_and_handles_encode_error(self):
        from .piece_frames import PieceFrames
        writer = PieceFrames(self.tmp_root / "session.jsonl", WORKSPACE_QUAD)
        image = np.full((720, 1280, 3), 99, np.uint8)
        unblock = Event()
        def broken(*args):
            unblock.wait(3)
            raise OSError("synthetic disk failure")
        with patch("jarvis_app.piece_frames.cv2.imencode", side_effect=broken):
            try:
                for _ in range(3):
                    self.assertIsNotNone(writer.submit(image, "board"))
                self.assertIsNone(writer.submit(image, "board"))
            finally:
                unblock.set()
                stats = writer.finish()
        self.assertEqual(stats, {"saved": 0, "missed": 4})
        self.assertTrue((image == 99).all())

    def test_diagnostics_are_read_only_and_refit_offsets(self):
        from .plane_diagnostics import analyze
        rig = self._make_piece_rig_dict()
        rig["anchors"]["tl"]["up"][3] -= 30
        book = pm.parse_visual_plane(rig, self.ranges, self.digest)
        original = book.anchors["tl"]
        report = analyze(book, book.piece_grasp.ref_center_px)
        self.assertEqual(book.anchors["tl"], original)
        self.assertTrue(report["grid_synthetic"])
        self.assertLess(report["up"]["max_anchor_error"], 0.001)
        self.assertEqual(report["up"]["source"][:5], list(book.piece_grasp.ref_piece_up[:5]))
        self.assertEqual(report["up"]["source"][5], 0)
        self.assertEqual(len(report["down"]["cells"]), 9)
        self.assertTrue(any(row[5] != 0 for row in report["up"]["cells"]))

    def test_piece_arm_timing_only(self):
        for delta, ms in ((21, 382), (174, 1558)):
            goal = (OBSERVE_POSE[0] + delta, *OBSERVE_POSE[1:])
            self.assertEqual(pd.plane_timing(OBSERVE_POSE, goal, piece_mode=True), (ms, 220))
            self.assertEqual(pd.plane_timing(OBSERVE_POSE, goal, piece_mode=False),
                             (pd.compute_smooth_duration_ms(OBSERVE_POSE, goal), 260))
        jaw = (*OBSERVE_POSE[:5], 495)
        self.assertEqual(pd.plane_timing(OBSERVE_POSE, jaw, piece_mode=True), (800, 260))

    def test_first_low_sample_stops_even_if_next_would_recover(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        for samples in ([3.6, 6.0], [4.8, 6.0], [5.0, 6.0], [5.1, 5.1]):
            bus = FakeBus(OBSERVE_POSE)
            log = self.enterContext((self.tmp_root / f"low-{samples[0]}.jsonl").open("w", encoding="utf8"))
            motion = pd.SmoothPlaneMotion(bus, OBSERVE_POSE, book, self._cancel(),
                                          log, enable_jaw=True, piece_mode=True)
            motion.start()
            original = bus.read_joint
            pending = list(samples)
            def read(j):
                row = original(j)
                if j == 5:
                    row.update(voltage_v=pending.pop(0), voltage_warning=True)
                return row
            bus.read_joint = read
            try:
                with self.assertRaises(pd.RobotError) as ctx:
                    motion.read()
                self.assertEqual(ctx.exception.code, "commission_precheck")
                self.assertEqual(motion.low, samples[0])
                self.assertEqual(pending, samples[1:])
            finally:
                motion.release()
            self.assertFalse(bus.enabled)

    def test_p2_waits_for_settling_without_reclosing(self):
        for values, trial, ok in [
            ([407,403,402,402,402,402],True,True),
            ([406,403,402,402,401,402],True,True),
            ([407,403,402,401,400,398],True,False),
            ([407,403,402,402,405,401],True,False),
            ([407,403,402],False,False),
            ([409,407,407],True,True),
        ]:
            motion = pd.SmoothPlaneMotion.__new__(pd.SmoothPlaneMotion)
            motion.slow_grip, motion.piece_mode = trial, True
            motion.target, motion.piece_grip = (0,)*5+(397,), None
            motion.output, motion.cancel = None, self._cancel()
            motion.stationary = Mock(side_effect=[(0,)*5+(x,) for x in values])
            with self.subTest(values=values,trial=trial), patch.object(pd,"journal"):
                if ok:
                    motion.monitor_piece_grip(504,397)
                    self.assertEqual(motion.piece_grip.baseline,values[-1])
                else:
                    with self.assertRaises(pd.RobotError):
                        motion.monitor_piece_grip(504,397)
                    self.assertIsNone(motion.piece_grip)
                self.assertEqual(motion.stationary.call_count,len(values))

    def test_piece_grip_contact_is_directional_and_bounded(self):
        for opened, target, sign in [(495, 394, 1), (394, 495, -1)]:
            contact = target + sign*14
            grip = pd.PieceGrip(opened, target, contact)
            for gap in (14, 13, 16):
                grip.check(target + sign*gap)
            for gap, code in [(17, "piece_grip_mismatch"), (-8, "piece_grip_mismatch"),
                              (9, "piece_grip_drift"), (0, "piece_grip_drift")]:
                with self.assertRaises(pd.RobotError) as ctx:
                    grip.check(target + sign*gap)
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(pd.RobotError):
            pd.PieceGrip(410, 400, 409).check(409)

    def test_p2_hover_frame_once_and_fresh(self):
        from threading import Condition
        from types import SimpleNamespace
        adapter = pd.VisualPlanePieceAdapter.__new__(pd.VisualPlanePieceAdapter)
        adapter.motion, adapter.pool, adapter.frames = Mock(), Mock(), Mock()
        adapter.location, adapter.cancel, adapter.output = "source_hover", Event(), None
        frame = np.zeros((60,80,3),dtype=np.uint8)
        view = SimpleNamespace(ready=Condition(),frame=frame,stamp=monotonic()+1)
        adapter.camera = SimpleNamespace(view=view)
        self.assertIsNone(adapter._save_hover_frame(view.stamp))
        for enabled in (False,True):
            adapter.save_hover = enabled
            with patch.object(pd,"wait",side_effect=[SimpleNamespace(done=x) for x in (False,False,True)]),patch.object(pd,"journal"):
                adapter._monitor(lambda: True)
            self.assertEqual(adapter.frames.submit.call_count,int(enabled))
        adapter.frames.submit.assert_called_once_with(frame,"hover")
        adapter.motion.follow.assert_not_called()

    def test_loaded_lift_j2_boundary(self):
        adapter = pd.VisualPlanePieceAdapter.__new__(pd.VisualPlanePieceAdapter)
        adapter.motion = Mock()
        adapter.motion.piece_grip = pd.PieceGrip(504, 397, 405)
        adapter.output = None
        target = (577, 496, 760, 741, 269, 397)
        actual = (579, 517, 765, 740, 271, 405)
        adapter._confirm = Mock(return_value=True)
        with patch.object(pd, "journal"):
            adapter.location = "grip_unverified"
            adapter.motion.stationary.return_value = actual
            adapter._check_hover(target, "抬升")
            self.assertIn("+21", adapter._confirm.call_args.args[0])
            for location, delta in (("source_hover", 21), ("piece_up_hold", 21),
                                    ("grip_unverified", 22), ("grip_unverified", -21)):
                adapter.location = location
                adapter.motion.stationary.return_value = (579, 496+delta, *actual[2:])
                with self.assertRaises(pd.RobotError):
                    adapter._check_hover(target, "抬升")
            adapter._confirm.assert_called_once()
            adapter.location = "grip_unverified"
            adapter.motion.stationary.side_effect = [actual, (579, 518, *actual[2:])]
            with self.assertRaises(pd.RobotError):
                adapter._check_hover(target, "抬升")

    def test_p2_paper_contact_stable_then_lift_or_slip(self):
        from contextlib import nullcontext
        rig = self._make_piece_rig_dict()
        for key in ("ref_piece_up", "ref_piece_open", "ref_piece_hold"):
            rig["piece_grasp"][key][5] = 394 if key == "ref_piece_hold" else 495
        self.rig_path.write_text(json.dumps(rig), encoding="utf8")
        for case in ("stable", "slip", "blocked", "decline", "empty", "shift", "low", "off_target"):
            state = {"board": ("",)*9, "robot_tokens": [(340., 250.)], "human_tokens": []}
            prompts = []
            def confirm(msg):
                prompts.append(msg)
                return not (case == "decline" and "随夹爪抬起" in msg)
            def move(pos):
                if pos[6] == 394:
                    pos[6] = {"blocked": 412, "empty": 397}.get(case, 408)
                    if case == "shift":
                        pos[1] += 21
                elif pos[6] == 408:
                    pos[6] = 396 if case=="slip" else 407
                    if case == "low":
                        pos[2] += 22
                elif pos[6] == 407 and case == "off_target":
                    pos[2] += 22
                elif pos[6] == 495 and pos[1] <= 535 and 440 <= pos[2] < 470:
                    state["board"] = ("", "", "", "", "X", "", "", "", "")
                    state["robot_tokens"] = []
            bus = FakeBus(list(OBSERVE_POSE), on_move=move)
            def run():
                return pd.run_plane_session(self.rig_path, "COM3", FakePieceView(state), self._cancel(),
                    confirm, lambda *_: None, mode="piece_cell", authorized=True,
                    bus_factory=lambda port: nullcontext(bus),
                    robot_factory=lambda port: FakeRobot(port, list(OBSERVE_POSE)), save_piece_frames=False)
            with self.subTest(case=case):
                if case=="stable":
                    self.assertTrue(run()["piece_verified"])
                    self.assertTrue(any("J6=407" in msg for msg in prompts))
                    self.assertTrue(any("空中松爪" in msg for msg in prompts))
                    self.assertEqual([m[6] for m in bus.moves if 6 in m],[495,394,495,EMPTY_JAW])
                else:
                    with self.assertRaises(ValueError if case=="decline" else pd.RobotError) as ctx:
                        run()
                    if case != "decline":
                        self.assertEqual(ctx.exception.code, {
                            "slip": "piece_grip_drift", "blocked": "piece_grip_mismatch",
                            "empty": "piece_grip_empty", "shift": "piece_closure_drift",
                            "low": "piece_hover_mismatch", "off_target": "piece_hover_mismatch",
                        }[case])
                    self.assertEqual(len(bus.moves), {"blocked": 4, "empty": 4, "shift": 4,
                                                      "off_target": 6}.get(case, 5))
                self.assertFalse(bus.enabled)

    def test_stop_before_descent_transfer_or_opening(self):
        from contextlib import nullcontext
        self.rig_path.write_text(json.dumps(self._make_piece_rig_dict()), encoding="utf8")
        for gate in ("继续将下探", "随夹爪抬起", "继续将空中松爪"):
            state = {"board": ("",) * 9, "robot_tokens": [(340., 250.)], "human_tokens": []}
            bus = FakeBus(list(OBSERVE_POSE))
            with self.subTest(gate=gate), self.assertRaisesRegex(ValueError, "未确认棋子"):
                pd.run_plane_session(self.rig_path, "COM3", FakePieceView(state), self._cancel(),
                    lambda msg: gate not in msg, lambda *_: None, mode="piece_cell", authorized=True,
                    bus_factory=lambda port: nullcontext(bus),
                    robot_factory=lambda port: FakeRobot(port, list(OBSERVE_POSE)), save_piece_frames=False)
            self.assertFalse(bus.enabled)
            self.assertEqual(bus.pos[6], OPEN_JAW if gate=="继续将下探" else HOLD_JAW)
            self.assertEqual(len(bus.moves), {"继续将下探":2, "随夹爪抬起":5, "继续将空中松爪":6}[gate])

    def test_1b_fixed_observation_handoff_to_p1(self):
        from threading import Condition
        from . import return_view as rv
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        pose = book.observe_pose
        actual = (pose[0]+2, *pose[1:])
        report = rv.capture(FakeRobot(book.port, pose), self.ranges, self.digest)
        view = Mock(ready=Condition(), stop=Event(), error="", seq=9, stamp=1.95,
                    frame=np.full((720,1280,3), 77, np.uint8))
        stamp = "empty-return-20261219-131500-000000"
        log = self.tmp_root/(stamp+".jsonl")
        with patch.object(rv,"LOG",self.tmp_root), log.open("w",encoding="utf8") as out:
            rv.journal(out,status="preflight",report=report)
            held = rv.HeldFrame()
            with patch.object(rv,"monotonic", side_effect=[1.,2.,3.]):
                held.observe(view, pose)
                held.observe(view, actual)
                view.frame[:] = 123
                held.observe(view, pose)
            rv.journal(out,status="released",target=pose,torque_release_confirmed=True)
            self.assertTrue(held.save(stamp,out,dict(positions=pose)))
        frame, pos = pt.load_fixed_piece_frame(book, self.tmp_root)
        self.assertEqual(pos,list(actual))
        self.assertTrue(np.all(frame==77))
        image = self.tmp_root/(stamp+"-calibration.png")
        image.write_bytes(b"mismatch")
        with self.assertRaisesRegex(ValueError,"不匹配"):
            pt.load_fixed_piece_frame(book, self.tmp_root)
        (self.tmp_root/"empty-return-20261219-131501-000000.jsonl").write_text(
            '{"status":"interrupted"}', encoding="utf8")
        with self.assertRaisesRegex(ValueError,"最近一次"):
            pt.load_fixed_piece_frame(book, self.tmp_root)
        for drift, timestamp in [(0,.1),(5,1.95)]:
            held = rv.HeldFrame()
            view.stamp=timestamp
            with patch.object(rv,"monotonic",side_effect=[1.,2.,3.]):
                held.observe(view,pose)
                held.observe(view,pose)
                held.observe(view,(pose[0]+drift,*pose[1:]))
            self.assertLess(len(held.poses),3)

    def test_piece_reteach_binds_fresh_frame_and_invalidates_old_samples(self):
        rig = self._make_piece_rig_dict()
        self.rig_path.write_text(json.dumps(rig), encoding="utf8")
        book = pm.load_visual_plane(self.rig_path)
        sample = (book.port, list(OBSERVE_POSE), list(map(list, book.limits)))
        view = Mock()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        view._fresh.side_effect = lambda *_: iter([frame])
        with patch.object(pt, "sample_stable_pose", return_value=sample) as read:
            _, (actual, captured), _ = pt.sample_piece_view(None, view, book, self.ranges, self.digest)
            self.assertIsNot(frame, captured)
            self.assertEqual(read.call_count, 2)
        shifted = list(actual)
        shifted[1] += 2
        with patch.object(pt, "sample_stable_pose", side_effect=[sample, (book.port, shifted, sample[2])]):
            with self.assertRaisesRegex(ValueError, "取景期间"):
                pt.sample_piece_view(None, view, book, self.ranges, self.digest)
        pixels = {k:v["pixel"] for k,v in rig["anchors"].items()}
        self.rig_path.with_suffix(".piece-view.json").write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            pt.save_anchor_pixels(self.rig_path, pixels, new_piece_view=[0]*6)
        self.assertEqual(json.loads(self.rig_path.read_text(encoding="utf8")), rig)
        pt.save_anchor_pixels(self.rig_path, pixels, new_piece_view=actual)
        saved = pm.load_visual_plane(self.rig_path)
        self.assertEqual(pd.load_piece_view_reference(self.rig_path, saved), tuple(actual[:5]))
        self.assertIsNone(saved.mapper)
        self.assertIsNone(saved.piece_grasp)
        self.assertTrue(all(a.up is None and a.down is None for a in saved.anchors.values()))
        backup = next(self.rig_path.parent.glob(self.rig_path.stem + ".bak-*.json"))
        self.assertEqual(json.loads(backup.read_text(encoding="utf8")), rig)
        with self.assertRaisesRegex(ValueError, "棋子重标"):
            pt.save_anchor_pixels(self.rig_path, {**pixels, "center": [630, 360]})

    def test_camera_pose_binding_and_drift(self):
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        path = self.rig_path.with_suffix(".piece-view.json")
        data = dict(rig_identity=book.identity, resolution=list(RESOLUTION),
                    actual=[533,413,707,803,271,388])
        path.write_text(json.dumps(data),encoding="utf8")
        ref = pd.load_piece_view_reference(self.rig_path, book)
        self.assertEqual(ref, (533,413,707,803,271))
        for bad in (dict(rig_identity="other"),dict(actual=[533,413,720,803,271,388]),
                    dict(resolution=[640,360])):
            path.write_text(json.dumps({**data,**bad}),encoding="utf8")
            with self.assertRaises(ValueError):
                pd.load_piece_view_reference(self.rig_path, book)
        bus = FakeBus(OBSERVE_POSE)
        with (self.tmp_root/"view.jsonl").open("w",encoding="utf8") as log:
            motion = pd.SmoothPlaneMotion(bus,OBSERVE_POSE,book,self._cancel(),log,
                                          enable_jaw=True,piece_mode=True)
            motion.view_reference = ref
            with self.assertRaises(pd.RobotError):
                motion.check_view((530,411,700,802,271,389))
            motion.check_view((530,411,706,802,271,389))

    def test_21_observe_gravity_trim_and_deadband(self):
        class GravitySagFakeBus(FakeBus):
            def __init__(self, start, sag: dict[int, int]):
                super().__init__(start)
                self.sag = dict(sag)

            def set_taught_targets(self, changes, **kwargs):
                self.writes.extend(changes)
                self.moves.append(dict(changes))
                self.goals.update(changes)
                for j, goal in changes.items():
                    # J6 无重力下垂，J1..J5 保持恒定重力滞后
                    self.pos[j] = int(goal) + (0 if j == 6 else self.sag.get(j, 0))

        rig_data = self._make_piece_rig_dict()
        book = pm.parse_visual_plane(rig_data, self.ranges, self.digest)
        from .stage.recipe import Point

        bus_ref = GravitySagFakeBus(OBSERVE_POSE, {1:2,2:14,3:12})
        with (self.tmp_root/"trim_ref.jsonl").open("w",encoding="utf8") as log:
            motion = pd.SmoothPlaneMotion(bus_ref,OBSERVE_POSE,book,self._cancel(),log,
                                          enable_jaw=True,piece_mode=True)
            motion.view_reference = (533,413,707,803,271)
            motion.start()
            bus_ref.pos.update({1:535,2:424,3:710})
            trimmed = motion.trim_observe_pose(OBSERVE_POSE)
            self.assertEqual(trimmed[0:3], (531,416,710))
            self.assertEqual(bus_ref.moves[-1], {1:529,2:402})
            motion.release()

        # 场景 A：J2 +12、J3 +10 重力下垂，应触发一次补偿写入（不动 J6），且后续纯 J6 不报 mixed_jaw_move
        bus = GravitySagFakeBus(OBSERVE_POSE, {2: 12, 3: 10})
        log_path_a = self.tmp_root / "trim_a.jsonl"
        with log_path_a.open("w", encoding="utf8") as log_buf:
            motion = pd.SmoothPlaneMotion(
                bus,
                OBSERVE_POSE,
                book,
                self._cancel(),
                log_buf,
                enable_jaw=True,
                accept_goal_write_enable=True,
            )
            motion.start()
            # 模拟抬回到观察位后产生重力静差
            bus.pos[2] = OBSERVE_POSE[1] + 12
            bus.pos[3] = OBSERVE_POSE[2] + 10
            moves_before = len(bus.moves)
            trimmed = motion.trim_observe_pose(OBSERVE_POSE)
            self.assertEqual(len(bus.moves), moves_before + 1)
            sent = bus.moves[-1]
            self.assertEqual(set(sent.keys()), {2, 3})
            self.assertNotIn(6, sent)
            self.assertEqual(sent[2], OBSERVE_POSE[1] - 9)
            self.assertEqual(sent[3], OBSERVE_POSE[2] - 8)
            self.assertLess(abs(trimmed[1] - OBSERVE_POSE[1]), 12)
            self.assertLess(abs(trimmed[2] - OBSERVE_POSE[2]), 10)
            self.assertEqual(motion.target, OBSERVE_POSE)
            # 补偿后紧接纯 J6 张爪不得触发 mixed_jaw_move
            motion.reach(Point("obs_open_jaw", OBSERVE_POSE[:5] + (OPEN_JAW,)), 1, final=True)
            self.assertEqual(motion.target, OBSERVE_POSE[:5] + (OPEN_JAW,))
        rows = [json.loads(line) for line in log_path_a.read_text(encoding="utf8").splitlines() if line.strip()]
        self.assertTrue(any(row.get("status") == "observe_trimmed" for row in rows))

        # 场景 B：静差 <= 3 步时不发任何总线写命令
        bus_small = GravitySagFakeBus(OBSERVE_POSE, {2: 3, 3: -2})
        log_path_b = self.tmp_root / "trim_b.jsonl"
        with log_path_b.open("w", encoding="utf8") as log_small_buf:
            motion_small = pd.SmoothPlaneMotion(
                bus_small,
                OBSERVE_POSE,
                book,
                self._cancel(),
                log_small_buf,
                enable_jaw=True,
                accept_goal_write_enable=True,
            )
            motion_small.start()
            bus_small.pos[2] = OBSERVE_POSE[1] + 3
            bus_small.pos[3] = OBSERVE_POSE[2] - 2
            moves_before_small = len(bus_small.moves)
            got_small = motion_small.trim_observe_pose(OBSERVE_POSE)
            self.assertEqual(len(bus_small.moves), moves_before_small)
            self.assertEqual(got_small[1], OBSERVE_POSE[1] + 3)
        rows_small = [json.loads(line) for line in log_path_b.read_text(encoding="utf8").splitlines() if line.strip()]
        self.assertFalse(any(row.get("status") == "observe_trimmed" for row in rows_small))

    def test_22_arm_target_trim_closes_6v_sag_without_breaking_fault_guard(self):
        class GravitySagFakeBus(FakeBus):
            def __init__(self, start, sag: dict[int, int]):
                super().__init__(start)
                self.sag = dict(sag)

            def set_taught_targets(self, changes, **kwargs):
                self.writes.extend(changes)
                self.moves.append(dict(changes))
                self.goals.update(changes)
                for j, goal in changes.items():
                    self.pos[j] = int(goal) + (0 if j == 6 else self.sag.get(j, 0))

        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        from .stage.recipe import Point

        hover_target = (532, 548, 711, 771, 270, HOLD_JAW)
        # 模拟 135612 第 9 步 (+3, +5, +10, +3, +1) 静差；测试夹具中 OPEN_JAW=398 < HOLD_JAW=455，开侧夹持缝隙为 -10
        sag = {1: 3, 2: 5, 3: 10, 4: 3, 5: 1}
        held_jaw = HOLD_JAW - 10
        bus = GravitySagFakeBus(hover_target, sag)
        log_path = self.tmp_root / "arm_trim_ok.jsonl"
        with log_path.open("w", encoding="utf8") as log_buf:
            motion = pd.SmoothPlaneMotion(
                bus,
                hover_target,
                book,
                self._cancel(),
                log_buf,
                enable_jaw=True,
                piece_mode=True,
                accept_goal_write_enable=True,
            )
            motion.start()
            motion.piece_grip = pd.PieceGrip(OPEN_JAW, HOLD_JAW, held_jaw)
            for j, delta in sag.items():
                bus.pos[j] = hover_target[j - 1] + delta
            bus.pos[6] = held_jaw
            moves_before = len(bus.moves)
            trimmed = motion.trim_arm_target(hover_target, label="source_lift")
            self.assertEqual(len(bus.moves), moves_before + 1)
            sent = bus.moves[-1]
            self.assertEqual(set(sent.keys()), {3})
            self.assertNotIn(6, sent)
            self.assertTrue(all(abs(trimmed[i] - hover_target[i]) <= 5 for i in range(5)))
            self.assertEqual(trimmed[5], held_jaw)
            self.assertEqual(motion.target, hover_target)
            # 微调后紧接纯 J6 松爪不得报 mixed_jaw_move
            motion.reach(Point("dst_open_jaw", hover_target[:5] + (OPEN_JAW,)), 1, final=True)
            self.assertEqual(motion.target, hover_target[:5] + (OPEN_JAW,))
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf8").splitlines() if line.strip()]
        self.assertTrue(any(row.get("status") == "arm_target_trimmed" for row in rows))

        # 死区内 (<= 2 步) 与超容差 (> PIECE_ARM_TOL) 均不得发总线写命令
        for case_name, err_map in (("deadband", {2: 2, 3: -2}), ("over_tol", {2: pd.PIECE_ARM_TOL + 2})):
            with self.subTest(case=case_name):
                bus_skip = GravitySagFakeBus(hover_target, err_map)
                log_skip = self.tmp_root / f"arm_trim_{case_name}.jsonl"
                with log_skip.open("w", encoding="utf8") as log_buf:
                    motion_skip = pd.SmoothPlaneMotion(
                        bus_skip,
                        hover_target,
                        book,
                        self._cancel(),
                        log_buf,
                        enable_jaw=True,
                        piece_mode=True,
                        accept_goal_write_enable=True,
                    )
                    motion_skip.start()
                    for j, delta in err_map.items():
                        bus_skip.pos[j] = hover_target[j - 1] + delta
                    moves_before_skip = len(bus_skip.moves)
                    got = motion_skip.trim_arm_target(hover_target, label="source_lift")
                    self.assertEqual(len(bus_skip.moves), moves_before_skip)
                    for j, delta in err_map.items():
                        self.assertEqual(got[j - 1], hover_target[j - 1] + delta)
                rows_skip = [json.loads(line) for line in log_skip.read_text(encoding="utf8").splitlines() if line.strip()]
                self.assertFalse(any(row.get("status") == "arm_target_trimmed" for row in rows_skip))

    def test_23_smooth_return_staggers_heavy_lift_from_destination(self):
        rig = self._make_piece_rig_dict()
        # 抬高目标位 J2 与观察位 J2 间距（>= 60 步），触发两段错峰抬升
        for key in ("ref_piece_up", "ref_piece_open", "ref_piece_hold"):
            rig["piece_grasp"][key][1] += 40
        book = pm.parse_visual_plane(rig, self.ranges, self.digest)
        dst_px = (640.0, 360.0)
        det = {"center_px": [340.0, 250.0], "resolution": list(RESOLUTION)}
        plan = pm.plan_dynamic_piece_move(book, book.mapper, det, dst_px, empty_jaw=EMPTY_JAW, smooth=True)
        names = [step.name for step in plan["place"]]
        mid_idx = next((i for i, n in enumerate(names) if n.endswith("to_piece_dst_lift_mid")), None)
        self.assertIsNotNone(mid_idx, f"未找到 piece_dst_lift_mid：{names}")
        dst_open = plan["dst_hover"][:5] + (plan["open_jaw"],)
        mid_pose = plan["place"][mid_idx].position
        self.assertEqual(mid_pose[0], dst_open[0])
        self.assertEqual(mid_pose[1], (dst_open[1] + book.observe_pose[1]) // 2)
        self.assertEqual(mid_pose[2], dst_open[2])
        self.assertEqual(mid_pose[3], book.observe_pose[3])
        self.assertEqual(mid_pose[4], book.observe_pose[4])
        self.assertEqual(mid_pose[5], plan["open_jaw"])
        _check_pose_bounds("piece_dst_lift_mid", mid_pose, self.ranges)
        open_idx = next(i for i, n in enumerate(names) if n.endswith("to_piece_dst_up_open"))
        self.assertGreater(mid_idx, open_idx)

    def test_24_empty_close_max_20261220_calibration(self):
        # 2026-12-20 标定 (504, 397)：实测空夹 398 须拦截，399/400 放行
        grip = pd.PieceGrip(504, 397, 399)
        for ok_jaw in (399, 400):
            grip.check(ok_jaw)
        with self.assertRaises(pd.RobotError) as ctx:
            grip.check(398)
        self.assertEqual(ctx.exception.code, "piece_grip_empty")
        # 方向判定兼容 opened < goal 的反向夹爪（使用临时登记映射测试方向分支）
        with patch.dict(pd.EMPTY_CLOSE_MAX, {(397, 504): 503}):
            rev_grip = pd.PieceGrip(397, 504, 502)
            rev_grip.check(502)
            with self.assertRaises(pd.RobotError) as rev_ctx:
                rev_grip.check(503)
            self.assertEqual(rev_ctx.exception.code, "piece_grip_empty")

    def test_25_piece_trim_once_no_stale_correction_and_guards(self):
        class LagFakeBus(FakeBus):
            def __init__(self, start, lag_j3: int):
                super().__init__(start)
                self.lag_j3 = lag_j3

            def set_taught_targets(self, changes, **kwargs):
                self.writes.extend(changes)
                self.moves.append(dict(changes))
                self.goals.update(changes)
                for j, goal in changes.items():
                    self.pos[j] = int(goal) + (self.lag_j3 if j == 3 else 0)

        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        hover = (532, 548, 711, 771, 270, OPEN_JAW)
        # 模拟 6 V 重负载恒定静差：J3 恒滞后目标 +20 步，初始实测偏差 +15 步
        # 首轮后剩余 +3，不再追调，也不把最初 +15 带入下探。
        bus = LagFakeBus(hover, 20)
        log_path = self.tmp_root / "trim_multipass.jsonl"
        with log_path.open("w", encoding="utf8") as log_buf:
            motion = pd.SmoothPlaneMotion(
                bus, hover, book, self._cancel(), log_buf,
                enable_jaw=True, piece_mode=True, accept_goal_write_enable=True,
            )
            motion.start()
            bus.pos[3] = hover[2] + 15
            moves_before = len(bus.moves)
            observed = motion.trim_arm_target(hover, label="source_lift")
            self.assertEqual(len(bus.moves), moves_before + 1)
            self.assertEqual(bus.moves[-1], {3: hover[2] - 17})
            self.assertEqual(observed[2] - hover[2], 3)
            bus.pos[1] = hover[0] + 5
            motion.trim_arm_target(hover, label="source_lift")
            self.assertEqual(len(bus.moves), moves_before + 1)
            for sent in bus.moves[moves_before:]:
                self.assertIn(3, sent)
                self.assertLessEqual(abs(sent[3] - hover[2]), pd.ARM_TRIM_MAX_STEPS)
                lo3, hi3 = motion.ranges[3]
                self.assertTrue(lo3 + MARGIN <= sent[3] <= hi3 - MARGIN)
            self.assertEqual(motion.target, hover)
            bus.pos[3] = hover[2] + pd.PIECE_ARM_TOL + 2
            moves_mid = len(bus.moves)
            motion.trim_arm_target(hover, label="source_lift")
            self.assertEqual(len(bus.moves), moves_mid)
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf8").splitlines() if line.strip()]
        trimmed_passes = [r.get("pass_index") for r in rows if r.get("status") == "arm_target_trimmed"]
        self.assertEqual(trimmed_passes, [1])

    def test_26_repeated_hover_readonly_and_nominal_descent(self):
        from .stage.recipe import Point
        book = pm.parse_visual_plane(self._make_piece_rig_dict(), self.ranges, self.digest)
        hover = (580, 500, 750, 741, 269, OPEN_JAW)
        down = (584, 535, 742, 741, 269, OPEN_JAW)
        bus = FakeBus(hover)
        log_path = self.tmp_root / "ff_down.jsonl"
        with log_path.open("w", encoding="utf8") as log_buf:
            motion = pd.SmoothPlaneMotion(
                bus, hover, book, self._cancel(), log_buf,
                enable_jaw=True, piece_mode=True, accept_goal_write_enable=True,
            )
            motion.start()
            for offsets in ((-1,7,5,3,1), (-1,7,6,5,2), (-1,8,5,3,1)):
                for j, delta in enumerate(offsets, 1):
                    bus.pos[j] = hover[j-1] + delta
                count = len(bus.moves)
                motion.trim_arm_target(hover, label="source_hover")
                self.assertEqual(len(bus.moves), count)
                motion.reach(Point("piece_src_up_to_piece_src_open", down), 1, final=True)
                self.assertEqual(bus.moves[-1], {1:down[0], 2:down[1], 3:down[2]})
                motion.reach(Point("return_to_hover", hover), 2, final=True)
                bus.pos[3] = hover[2] + 13
                count = len(bus.moves)
                motion.trim_arm_target(hover, label="destination_hover")
                self.assertEqual(len(bus.moves), count)
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf8").splitlines() if line.strip()]
        pendings = [r for r in rows if r.get("status") == "pending_target"]
        self.assertEqual(len(pendings), 6)
        self.assertTrue(all("feedforward" not in row for row in pendings))
        self.assertLessEqual(pendings[0]["speed"], pd.PIECE_DOWN_SPEED)
        self.assertGreaterEqual(pendings[0]["duration_ms"], 700)

    def test_27_piece_close_slowdown_and_victory_sweep_staggered_lift(self):
        from .stage.recipe import Point
        rig = self._make_piece_rig_dict()
        for key in ("ref_piece_up", "ref_piece_open", "ref_piece_hold"):
            rig["piece_grasp"][key][1] += 40
        book = pm.parse_visual_plane(rig, self.ranges, self.digest)
        grid = _grid_points((420.0, 115.0), 130.0)
        marks = ("O", "O", "X", "O", "X", "", "X", "", "")
        cells, steps = pm.plan_victory_sweep(book, dict(marks=marks, grid_px=grid, resolution=RESOLUTION), EMPTY_JAW)
        self.assertEqual(cells, (3, 5, 7))
        self._assert_plan_safe(steps)
        names = [step.name for step in steps]
        mid_step = next((s for s in steps if s.name.endswith("to_win_lift_mid")), None)
        self.assertIsNotNone(mid_step, f"未插入 win_lift_mid：{names}")
        top_step = next((s for s in steps if s.name.endswith("to_win_lift_top")), None)
        self.assertIsNotNone(top_step, f"未插入 win_lift_top：{names}")
        self.assertEqual(steps[-1].position, OBSERVE_POSE)

        # 验证闭爪降速与胜利划线错峰抬升限速
        bus = FakeBus(OBSERVE_POSE)
        log_path = self.tmp_root / "close_and_win.jsonl"
        with log_path.open("w", encoding="utf8") as log_buf:
            motion = pd.SmoothPlaneMotion(
                bus, OBSERVE_POSE, book, self._cancel(), log_buf,
                enable_jaw=True, piece_mode=True, accept_goal_write_enable=True,
            )
            motion.start()
            motion.reach(Point("piece_src_open_to_piece_src_hold", OBSERVE_POSE[:5] + (HOLD_JAW,)), 1, final=True)
            win_start = (OBSERVE_POSE[0] + 20, OBSERVE_POSE[1] + 80, *OBSERVE_POSE[2:])
            bus.pos.update(enumerate(win_start, 1))
            motion.target = win_start
            motion.reach(Point("win_8_to_win_lift_mid", (win_start[0], win_start[1] - 40, *OBSERVE_POSE[2:])), 2)
            motion.reach(Point("win_lift_mid_to_win_lift_top", (win_start[0], *OBSERVE_POSE[1:])), 3)
            motion.reach(Point("win_lift_top_to_view", OBSERVE_POSE), 4, final=True)
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf8").splitlines() if line.strip()]
        by_phase = {r["phase"]: r for r in rows if r.get("status") == "pending_target"}
        self.assertEqual(by_phase["piece_src_open_to_piece_src_hold"]["speed"], 140)
        self.assertGreaterEqual(by_phase["piece_src_open_to_piece_src_hold"]["duration_ms"], pd.PIECE_CLOSE_DURATION_MS)
        for ph in ("win_8_to_win_lift_mid", "win_lift_mid_to_win_lift_top"):
            self.assertLessEqual(by_phase[ph]["speed"], 130)
            self.assertGreaterEqual(by_phase[ph]["duration_ms"], 850)
