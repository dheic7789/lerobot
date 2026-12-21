"""观察位 5 点视觉平面定位基础冒烟测试（纯离线假串口与合成图像）。"""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from threading import Event
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from . import chess_desk
from . import plane_desk as pd
from . import plane_map as pm
from . import plane_teach as pt
from .check_fixed_desk import FakeBus, FakeRobot
from .fixed_rig import DEFAULT_RANGES
from .preflight import load_ranges


def _make_sample_plane_rig(ranges, digest) -> dict:
    # 1280x720 工作区四边形 [140..1140] x [70..650]
    anchors = {
        "tl": {"pixel": [140.0, 70.0], "up": [600, 440, 730, 760, 269, 430], "down": [600, 470, 760, 750, 269, 430]},
        "tr": {"pixel": [1140.0, 70.0], "up": [460, 440, 730, 760, 269, 430], "down": [460, 470, 760, 750, 269, 430]},
        "br": {"pixel": [1140.0, 650.0], "up": [460, 470, 750, 740, 269, 430], "down": [460, 500, 780, 730, 269, 430]},
        "bl": {"pixel": [140.0, 650.0], "up": [600, 470, 750, 740, 269, 430], "down": [600, 500, 780, 730, 269, 430]},
        # 故意加入非零二次重力残差
        "center": {"pixel": [640.0, 360.0], "up": [530, 463, 746, 750, 269, 430], "down": [530, 493, 776, 740, 269, 430]},
    }
    return {
        "kind": "visual_plane_rig",
        "version": 1,
        "workcell": {
            "port": "COM3",
            "internal_limits": [[0, 1023] for _ in range(6)],
            "software_ranges_sha256": digest,
        },
        "observe_pose": [531, 410, 698, 803, 269, 386],
        "resolution": [1280, 720],
        "anchors": anchors,
        "via": {"to_pen": [], "to_board": [], "to_piano": []},
        "pen_grasp": {
            "search_roi_xywh": [150, 80, 280, 160],
            "ref_center_px": [290.0, 160.0],
            "ref_axis_deg": 0.0,
            "ref_pen_up": [580, 438, 725, 760, 269, 386],
            "ref_pen_open": [580, 476, 762, 752, 269, 386],
            "ref_pen_hold": [580, 476, 762, 752, 269, 430],
            "j5_steps_per_deg": 1.0,
            "max_angle_deg": 25.0,
            "max_j5_delta_steps": 70,
        },
        "piano_ref": {
            "left": {
                "key": 1,
                "pixel": [160.0, 560.0],
                "up": [588, 455, 738, 760, 269, 386],
                "down": [588, 485, 768, 750, 269, 386],
            },
            "right": {
                "key": 8,
                "pixel": [580.0, 560.0],
                "up": [482, 455, 738, 760, 269, 386],
                "down": [482, 485, 768, 750, 269, 386],
            },
        },
    }


def _render_plane_scene(board, *, pen_center=(290, 160), pen_present=True, board_offset=(0, 0), piano_offset=(0, 0)):
    """生成 1280x720 合成图：右侧棋盘 + 左上横放粗黑笔 + 左下方 8 键玩具琴（互不重叠）。"""
    img = np.full((720, 1280, 3), 240, dtype=np.uint8)
    # 右侧棋盘 [680..1100] x [80..500]
    x0, y0, cell = 680 + board_offset[0], 80 + board_offset[1], 140
    for i in range(4):
        cv2.line(img, (x0 + i * cell, y0), (x0 + i * cell, y0 + 3 * cell), (25, 25, 25), 5)
        cv2.line(img, (x0, y0 + i * cell), (x0 + 3 * cell, y0 + i * cell), (25, 25, 25), 5)
    for idx, mark in enumerate(board):
        cx = x0 + (idx % 3) * cell + cell // 2
        cy = y0 + (idx // 3) * cell + cell // 2
        if mark == "O":
            cv2.circle(img, (cx, cy), 32, (20, 20, 20), 6)
        elif mark == "X":
            cv2.line(img, (cx - 17, cy), (cx + 17, cy), (20, 20, 20), 6)

    if pen_present:
        px, py = int(pen_center[0]), int(pen_center[1])
        cv2.line(img, (px - 55, py), (px + 55, py), (15, 15, 15), 14)

    # 左下方 8 键白键 [160..580] (pitch=60)：红字在 y=560，黑键在上方 y=486..518，红底座在下方 y=602..626
    kx0, pitch = 160 + piano_offset[0], 60
    gy = 560 + piano_offset[1]
    cv2.rectangle(img, (kx0 - 38, gy - 76), (kx0 + 7 * pitch + 38, gy + 42), (252, 252, 252), -1)
    cv2.rectangle(img, (kx0 - 38, gy + 42), (kx0 + 7 * pitch + 38, gy + 66), (20, 20, 225), -1)
    for i in range(8):
        cx = kx0 + i * pitch
        cv2.rectangle(img, (cx - 6, gy - 6), (cx + 6, gy + 6), (20, 20, 225), -1)
    for i in range(7):
        gx = kx0 + int((i + 0.5) * pitch)
        cv2.rectangle(img, (gx - 9, gy - 74), (gx + 9, gy - 42), (15, 15, 15), -1)
    return img


class FakePlaneView:
    def __init__(self, state):
        self.state = state
        self.error = ""
        self.stamp = monotonic()
        self.seq = 1
        self.overlay = False
        self.overlay_note = ""

    def _fresh(self, cancel, timeout):
        for _ in range(12):
            if cancel.is_set():
                return
            self.seq += 1
            self.stamp = monotonic()
            yield _render_plane_scene(
                self.state["board"],
                pen_center=self.state.get("pen_center", (290, 160)),
                pen_present=self.state.get("pen_present", True),
                board_offset=self.state.get("board_offset", (0, 0)),
                piano_offset=self.state.get("piano_offset", (0, 0)),
            )

    def close(self):
        pass


class PlaneSmokeTest(TestCase):
    def test_keyboard_second_pass(self):
        from types import SimpleNamespace
        from .toy_piano import locate
        def camera(frames):
            return pd.FixedCamera(SimpleNamespace(_fresh=lambda *_: iter(frames)), Event())
        scene = _render_plane_scene([""]*9)
        faint = scene.copy()
        faint[554:567,154:167] = (182,182,220)
        for frame in (faint, cv2.convertScaleAbs(scene, alpha=.45)):
            with self.assertRaises(ValueError):
                locate(frame)
            cam = camera([frame]*3)
            self.assertEqual(cam.read_piano_cue()["side"], "front")
            np.testing.assert_allclose(cam.read_piano()["upright_px"], locate(scene), atol=1)
            with self.assertRaises(ValueError):
                camera([frame]*2).read_piano()
        faint[554:567,154:167] = 252
        with self.assertRaisesRegex(ValueError, "piano_missing"):
            camera([faint]*5).read_piano()
        with self.assertRaisesRegex(ValueError, "piano_unstable"):
            camera([scene, np.roll(scene, 25, axis=1), scene]).read_piano()

    def test_partial_piano_is_only_a_cue(self):
        from .toy_piano import piano_cue, locate
        scene = _render_plane_scene([""]*9)
        crop = scene[400:700, 85:320]
        np.testing.assert_allclose(piano_cue(crop), [135,160], atol=1)
        with self.assertRaises(ValueError):
            locate(crop)
        for incomplete in (crop[:,:175], crop[:190], crop[190:]):
            with self.assertRaises(ValueError):
                piano_cue(incomplete)
        # With black keys beyond the edge, three red labels plus the
        # continuous red rim can still indicate side, never note identity.
        from types import SimpleNamespace
        edge = np.full_like(scene, 220)
        strip = cv2.rotate(crop[129:245], cv2.ROTATE_90_CLOCKWISE)
        edge[200:200+len(strip),-strip.shape[1]:] = strip
        def direction(frames):
            view = SimpleNamespace(_fresh=lambda *_: iter(frames))
            return pd.FixedCamera(view, Event()).read_piano_cue()["side"]
        mirror = cv2.flip(edge,1)
        self.assertEqual(direction([edge]*3),"right")
        self.assertEqual(direction([mirror]*3),"left")
        self.assertEqual(direction([scene]*3),"front")
        with self.assertRaises(ValueError):
            direction([edge,mirror,edge,mirror])
        with self.assertRaises(ValueError):
            direction([np.minimum(edge,mirror)]*3)

    def setUp(self):
        self.ranges, self.digest = load_ranges(DEFAULT_RANGES)
        self.tmp_root = Path(__file__).resolve().parents[1] / "runtime" / f"_test_plane_smoke_{id(self)}"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.rig_path = self.tmp_root / "visual_plane.json"
        self.rig_data = _make_sample_plane_rig(self.ranges, self.digest)
        self.rig_path.write_text(json.dumps(self.rig_data, indent=2), encoding="utf8")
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

    def test_1_exact_5pt_interpolation_with_bubble(self):
        book = pm.load_visual_plane(self.rig_path, DEFAULT_RANGES)
        mapper = book.mapper
        self.assertIsNotNone(mapper)
        self.assertTrue(any(abs(x) > 0.5 for x in mapper.center_residual_up))
        for name in pm.ANCHOR_ORDER:
            anchor = book.anchors[name]
            pred_up = mapper.predict_pose(anchor.pixel, "up", 430)
            pred_down = mapper.predict_pose(anchor.pixel, "down", 430)
            self.assertEqual(pred_up, anchor.up)
            self.assertEqual(pred_down, anchor.down)

    def test_2_out_of_workspace_rejected(self):
        book = pm.load_visual_plane(self.rig_path, DEFAULT_RANGES)
        mapper = book.mapper
        for bad_px in [(50.0, 360.0), (1250.0, 360.0), (640.0, 20.0), (640.0, 700.0)]:
            with self.assertRaises(ValueError) as ctx:
                mapper.predict_pose(bad_px, "up", 430)
            self.assertIn("workspace_out_of_bounds", str(ctx.exception))

    def test_3_plane_teach_cli_init_status_dry_run(self):
        init_path = self.tmp_root / "init_plane.json"
        self.assertEqual(pt.main(["--rig", str(init_path), "--init"]), 0)
        self.assertEqual(pt.main(["--rig", str(init_path), "--status"]), 0)
        self.assertEqual(pt.main(["--rig", str(self.rig_path), "--status"]), 0)
        self.assertEqual(pt.main(["--rig", str(self.rig_path), "--dry-run", "round"]), 0)

    def test_4_simulated_round_session_end_to_end(self):
        start = (531, 410, 698, 803, 269, 386)
        state = {"board": [""] * 9, "pen_center": (290, 160), "pen_present": True}
        human_moves = iter([0, 1, 2])  # 人在 1, 2, 3 格画 O，或由 AI 对弈完胜负平
        holding = {"flag": False}

        def on_move(pos):
            # 根据 J6 开度与落笔高度粗略模拟物理取笔/落笔状态
            pass

        bus = FakeBus(start, on_move=on_move)
        view = FakePlaneView(state)

        @contextmanager
        def bus_factory(port):
            yield bus

        # 监听 notify 与 confirm，在人回合落 O，在 AI 画横前将对应格填入 X 供放笔回位后视觉复核
        current_ai_cell = {"idx": None}

        def confirm(msg):
            if "画一个 O" in msg:
                for idx in human_moves:
                    if state["board"][idx] == "":
                        state["board"][idx] = "O"
                        break
                else:
                    for i, v in enumerate(state["board"]):
                        if v == "":
                            state["board"][i] = "O"
                            break
            return True

        def notify(msg, board, pending):
            if pending is not None:
                current_ai_cell["idx"] = pending
            if "画短横" in msg and current_ai_cell["idx"] is not None:
                state["board"][current_ai_cell["idx"]] = "X"

        res = pd.run_plane_session(
            self.rig_path,
            "COM3",
            view,
            self._cancel(),
            confirm,
            notify,
            mode="round",
            authorized=True,
            use_mic=True,
            hear_fn=lambda play: (play(), 1)[1],
            require_mic_match=False,
            bus_factory=bus_factory,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "plane_round")
        self.assertTrue(res["torque_release_confirmed"])
        self.assertIn(res["result"], ("X", "O", "draw"))
        self.assertTrue(res["verified_dashes"])
        ev_file = self.rig_path.parent / "sessions" / res["evidence_file"]
        evidence = json.loads(ev_file.read_text(encoding="utf8"))
        self.assertEqual(evidence["kind"], "visual_plane_evidence")
        self.assertTrue(all(r["audio_mode"] == "arm_physical" and r["synth_audio"] is False for r in evidence["result"]["piano_records"]))

    def test_5_chess_desk_cli_guards_and_dry_run(self):
        chess_desk.main(["--dry-run"])
        with self.assertRaises(SystemExit):
            chess_desk.main(["--plane-calibrate", "--port", "COM3", "--confirm"])
        with self.assertRaises(SystemExit):
            chess_desk.main(["--plane-rig", str(self.rig_path), "--port", "COM3"])
        with self.assertRaises(SystemExit):
            chess_desk.main(["--plane-rig", str(self.rig_path), "--fixed-rig", str(self.rig_path), "--port", "COM3", "--confirm"])

    def test_6_board_and_piano_geometric_toctou_aborts_safely(self):
        start = (531, 410, 698, 803, 269, 386)

        # 1. 棋盘仅平移（不改变任何棋子符号），确认后必须中止并释放扭矩
        bus1 = FakeBus(start)
        state1 = {"board": [""] * 9, "pen_center": (290, 160), "board_offset": (0, 0)}

        @contextmanager
        def bf1(port):
            yield bus1

        def confirm1(msg):
            if "视觉锁定第" in msg:
                state1["board_offset"] = (20, 0)
            return True

        with self.assertRaisesRegex(ValueError, "棋盘网格发生移动"):
            pd.run_plane_session(
                self.rig_path,
                "COM3",
                FakePlaneView(state1),
                self._cancel(),
                confirm1,
                lambda *a: None,
                mode="cell5",
                authorized=True,
                bus_factory=bf1,
                robot_factory=lambda port: FakeRobot(port, start),
            )
        self.assertEqual(bus1.enabled, set())

        # 2. 玩具琴在确认后被平移，必须中止并释放扭矩
        bus2 = FakeBus(start)
        state2 = {"board": [""] * 9, "piano_offset": (0, 0)}

        @contextmanager
        def bf2(port):
            yield bus2

        def confirm2(msg):
            if "弹琴验收" in msg:
                state2["piano_offset"] = (25, 0)
            return True

        with self.assertRaisesRegex(ValueError, "琴位置发生移动"):
            pd.run_plane_session(
                self.rig_path,
                "COM3",
                FakePlaneView(state2),
                self._cancel(),
                confirm2,
                lambda *a: None,
                mode="piano_win",
                authorized=True,
                bus_factory=bf2,
                robot_factory=lambda port: FakeRobot(port, start),
            )
        self.assertEqual(bus2.enabled, set())

    def test_7_partial_calibration_and_resolution_change_guards(self):
        # 仅有 4 角点+中心像素（未采关节）时，越界 pen_grasp 必须被直接拒收
        partial = json.loads(json.dumps(self.rig_data))
        for k in pm.ANCHOR_ORDER:
            partial["anchors"][k].pop("up")
            partial["anchors"][k].pop("down")
        partial["pen_grasp"]["ref_center_px"] = [40.0, 40.0]
        with self.assertRaisesRegex(ValueError, "workspace_out_of_bounds"):
            pm.parse_visual_plane(partial, self.ranges, self.digest)

        # 分辨率变更时 save_anchor_pixels 必须清空旧分辨率采样关节
        p = self.tmp_root / "res_change.json"
        p.write_text(json.dumps(self.rig_data, indent=2), encoding="utf8")
        updated = pt.save_anchor_pixels(
            p,
            {k: tuple(self.rig_data["anchors"][k]["pixel"]) for k in pm.ANCHOR_ORDER},
            DEFAULT_RANGES,
            resolution=(1920, 1080),
        )
        for k in pm.ANCHOR_ORDER:
            self.assertNotIn("up", updated["anchors"][k])
            self.assertNotIn("down", updated["anchors"][k])

    def test_8_load_1b_observation_png_unicode_path(self):
        obs_dir = self.tmp_root / "观察截图"
        obs_dir.mkdir(parents=True, exist_ok=True)
        with self.assertRaisesRegex(ValueError, "尚未找到 1b 观察位截图"):
            pt.find_latest_observation_png(obs_dir)

        old_p = obs_dir / "empty-return-20261218-100000-000001-hold-raw.png"
        new_p = obs_dir / "empty-return-20261218-100001-000002-hold-grid.png"
        img1 = np.full((720, 1280, 3), 120, dtype=np.uint8)
        img2 = np.full((720, 1280, 3), 210, dtype=np.uint8)
        _, b1 = cv2.imencode(".png", img1)
        _, b2 = cv2.imencode(".png", img2)
        b1.tofile(str(old_p))
        b2.tofile(str(new_p))
        import os
        os.utime(old_p, (1000, 1000))
        os.utime(new_p, (2000, 2000))

        latest = pt.find_latest_observation_png(obs_dir)
        self.assertEqual(latest, new_p)
        loaded = pt.load_bgr_image(latest)
        self.assertEqual(loaded.shape, (720, 1280, 3))
        self.assertEqual(int(loaded[10, 10, 0]), 210)

    def test_9_plane_session_starts_from_arbitrary_safe_pose(self):
        # 从远非观察位的桌面实测静止位直接启动 V2 取放笔，无需提前手扶凑近观察位
        start = (465, 491, 781, 748, 256, 385)
        bus = FakeBus(start)
        state = {"board": [""] * 9, "pen_center": (290, 160), "pen_present": True}

        @contextmanager
        def bus_factory(port):
            yield bus

        res = pd.run_plane_session(
            self.rig_path,
            "COM3",
            FakePlaneView(state),
            self._cancel(),
            lambda msg: True,
            lambda *a: None,
            mode="pen",
            authorized=True,
            bus_factory=bus_factory,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "plane_pen")
        self.assertTrue(res["torque_release_confirmed"])
        self.assertTrue(res["returned_pen_aligned"])
        self.assertEqual(bus.enabled, set())
        # smooth 模式下：entry(2步) + pickup(4步) + putback(4步) 共 10 步硬件同步直达，而非上百碎点
        self.assertLessEqual(len(bus.moves), 12)
