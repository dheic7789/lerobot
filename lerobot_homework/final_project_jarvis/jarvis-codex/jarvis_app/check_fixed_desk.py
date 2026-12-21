"""离线端到端回归：覆盖 fixed_rig、fixed_desk、fixed_teach 与单窗口 chess_desk 固定工位模式。

纯内存假串口 + 合成相机图，绝不打开真实串口、相机、麦克风或机械臂。
"""

from contextlib import contextmanager
import json
from pathlib import Path
from threading import Event
from time import monotonic
import tkinter as tk
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from . import fixed_desk as fd
from . import fixed_rig as fr
from . import fixed_teach as ft
from .chess_desk import ChessDesk
from .preflight import load_ranges
from .robot import RobotError


RANGES_PATH = fr.DEFAULT_RANGES


def _make_sample_rig_dict(ranges, digest):
    obs = [531, 410, 698, 803, 269, 386]
    pen_up = [580, 440, 720, 760, 269, 386]
    pen_open = [580, 480, 760, 760, 269, 386]
    pen_hold = [580, 480, 760, 760, 269, 430]
    poses = {
        "board_view_empty": obs,
        "pen_up": pen_up,
        "pen_open": pen_open,
        "pen_hold": pen_hold,
        "piano_view": [450, 420, 710, 790, 269, 386],
    }
    for n in range(1, 10):
        dx = ((n - 1) % 3 - 1) * 18
        dy = ((n - 1) // 3 - 1) * 14
        poses[f"cell{n}_a_up"] = [520 + dx, 460 + dy, 740, 740, 269, 430]
        poses[f"cell{n}_a_down"] = [520 + dx, 485 + dy, 765, 735, 269, 430]
        poses[f"cell{n}_b_down"] = [532 + dx, 485 + dy, 765, 735, 269, 430]
        poses[f"cell{n}_b_up"] = [532 + dx, 460 + dy, 740, 740, 269, 430]
    for idx, k in enumerate(fr.ENDING_KEYS):
        poses[f"key{k}_up"] = [430 + idx * 14, 450, 735, 780, 269, 386]
        poses[f"key{k}_down"] = [430 + idx * 14, 475, 755, 775, 269, 386]
    return {
        "kind": "fixed_desk_rig",
        "version": 1,
        "workcell": {
            "port": "COM3",
            "internal_limits": [[0, 1023] for _ in range(6)],
            "software_ranges_sha256": digest,
        },
        "poses": poses,
        "pen_ref": {
            "roi_xywh": [50, 40, 220, 120],
            "center_px": [160.0, 100.0],
            "axis_deg": 0.0,
            "max_center_px": 35.0,
            "max_angle_deg": 15.0,
        },
    }


def _render_scene(board, *, pen_present=True, pen_offset=(0, 0)):
    """生成 960x600 已转正合成图：右侧清晰 3x3 棋盘 + 左上角笔座 ROI 中的粗黑笔。"""
    img = np.full((600, 960, 3), 240, dtype=np.uint8)
    # 棋盘区域 [340..790] x [90..540]
    x0, y0, cell = 340, 90, 150
    for i in range(4):
        x = x0 + i * cell
        y = y0 + i * cell
        cv2.line(img, (x, y0), (x, y0 + 3 * cell), (25, 25, 25), 5)
        cv2.line(img, (x0, y), (x0 + 3 * cell, y), (25, 25, 25), 5)
    for idx, mark in enumerate(board):
        cx = x0 + (idx % 3) * cell + cell // 2
        cy = y0 + (idx // 3) * cell + cell // 2
        if mark == "O":
            cv2.circle(img, (cx, cy), 34, (20, 20, 20), 6)
        elif mark == "X":
            # 居中近水平短横，约格宽 25% (~38px)
            cv2.line(img, (cx - 19, cy), (cx + 19, cy), (20, 20, 20), 6)
    if pen_present:
        px, py = 160 + pen_offset[0], 100 + pen_offset[1]
        cv2.line(img, (px - 55, py), (px + 55, py), (15, 15, 15), 14)
    return img


class FakeView:
    def __init__(self, state):
        self.state = state
        self.error = ""
        self.stamp = monotonic()
        self.seq = 1
        self.overlay = False
        self.overlay_note = ""

    def _fresh(self, cancel, timeout):
        for _ in range(10):
            if cancel.is_set():
                return
            self.seq += 1
            self.stamp = monotonic()
            yield _render_scene(
                self.state["board"],
                pen_present=self.state.get("pen_present", True),
                pen_offset=self.state.get("pen_offset", (0, 0)),
            )

    def preview(self, prev, size):
        return prev, None

    def close(self):
        pass


class FakeBus:
    def __init__(self, start, *, auto_enable=False, fail_release=False, fail_at_step=None, on_move=None):
        self.pos = dict(enumerate(start, 1))
        self.goals = self.pos.copy()
        self.enabled = set()
        self.writes = []
        self.moves = []
        self.auto_enable = auto_enable
        self.fail_release = fail_release
        self.fail_at_step = fail_at_step
        self.on_move = on_move

    def read_joint(self, j):
        return {
            "id": j,
            "position_steps": self.pos[j],
            "voltage_v": 6.0,
            "internal_limits_steps": (0, 1023),
            "torque_register": self.read_torque(j),
        }

    def read_torque(self, j):
        return int(j in self.enabled)

    def set_goal(self, j, value):
        self.writes.append(j)
        self.goals[j] = value
        if self.auto_enable:
            self.enabled.add(j)

    def set_torque(self, j, value):
        self.writes.append(j)
        if value:
            self.enabled.add(j)
        elif not self.fail_release:
            self.enabled.discard(j)

    def read_goal(self, j):
        return self.goals[j]

    def set_taught_targets(self, changes):
        self.writes.extend(changes)
        self.moves.append(dict(changes))
        if self.fail_at_step is not None and len(self.moves) == self.fail_at_step:
            raise RobotError("telemetry_missing", "J4 回读不完整")
        self.goals.update(changes)
        self.pos.update(changes)
        if self.on_move:
            self.on_move(self.pos)


class FakeRobot:
    mode = "real_read_only"

    def __init__(self, port, start):
        self.port = port
        self.start = start

    def state(self):
        return {
            "mode": self.mode,
            "joints": [
                {
                    "id": i,
                    "position_steps": v,
                    "voltage_v": 6.0,
                    "torque_register": 0,
                    "internal_limits_steps": [0, 1023],
                }
                for i, v in enumerate(self.start, 1)
            ],
        }


class FixedDeskPipelineTest(TestCase):
    def setUp(self):
        self.ranges, self.digest = load_ranges(RANGES_PATH)
        self.tmp_root = Path(__file__).resolve().parents[1] / "runtime" / f"_test_fixed_{id(self)}"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.rig_path = self.tmp_root / "fixed_rig.json"
        self.rig_data = _make_sample_rig_dict(self.ranges, self.digest)
        self.rig_path.write_text(json.dumps(self.rig_data, indent=2), encoding="utf8")
        self.clock = 0.0

        def tick():
            self.clock += 0.08
            return self.clock

        self.enterContext(patch("jarvis_app.stage.supervised.monotonic", side_effect=tick))
        self.enterContext(patch("jarvis_app.fixed_desk.monotonic", side_effect=tick))

    def _cancel(self):
        ev = Event()
        self.enterContext(patch.object(ev, "wait", return_value=False))
        return ev

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_rig_validation_and_pen_alignment(self):
        book = fr.load_fixed_rig(self.rig_path, RANGES_PATH)
        routes = fr.compile_fixed_routes(book, mode="round")
        self.assertTrue(routes.pickup)
        self.assertTrue(routes.putback)
        self.assertEqual(len([d for d in routes.draws if d]), 9)
        self.assertEqual(set(routes.keys), set(fr.ENDING_KEYS))

        ok, detail = fr.check_pen_alignment({"center_px": [165.0, 102.0], "axis_deg": 4.0}, book.pen_ref)
        self.assertTrue(ok, detail)
        ok_bad, _ = fr.check_pen_alignment({"center_px": [220.0, 100.0], "axis_deg": 0.0}, book.pen_ref)
        self.assertFalse(ok_bad)
        ok_ang, _ = fr.check_pen_alignment({"center_px": [160.0, 100.0], "axis_deg": 30.0}, book.pen_ref)
        self.assertFalse(ok_ang)

        # 同时移动臂体和夹爪必须被拒绝
        with self.assertRaises(ValueError):
            fr.interpolate_leg("bad", (531, 410, 698, 803, 269, 386), (540, 410, 698, 803, 269, 430), self.ranges)

    def test_pen_trial_from_1708_supported_start(self):
        start = (502, 401, 848, 842, 282, 386)
        bus = FakeBus(start)
        state = {"board": [""] * 9, "pen_present": True}
        view = FakeView(state)

        @contextmanager
        def bus_factory(port):
            yield bus

        res = fd.run_fixed_session(
            self.rig_path,
            "COM3",
            view,
            self._cancel(),
            lambda msg: True,
            lambda msg, b, p: None,
            mode="pen",
            authorized=True,
            bus_factory=bus_factory,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "fixed_pen")
        self.assertTrue(res["returned_pen_aligned"])
        self.assertTrue(res["torque_release_confirmed"])
        self.assertFalse(bus.enabled)

    def test_cell5_trial_success_and_no_retry_on_missing_ink(self):
        start = (531, 410, 698, 803, 269, 386)
        # 1) 正常画横：当落笔点经过 cell5_b_down 时，纸面第 5 格出现短横 "X"
        state = {"board": [""] * 9, "pen_present": True}
        b_down = tuple(self.rig_data["poses"]["cell5_b_down"])

        def on_move(pos):
            if tuple(pos[j] for j in range(1, 7)) == b_down:
                state["board"][4] = "X"

        bus = FakeBus(start, on_move=on_move)
        view = FakeView(state)

        @contextmanager
        def bus_factory(port):
            yield bus

        res = fd.run_fixed_session(
            self.rig_path,
            "COM3",
            view,
            self._cancel(),
            lambda msg: True,
            lambda msg, b, p: None,
            mode="cell5",
            authorized=True,
            bus_factory=bus_factory,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "fixed_cell")
        self.assertTrue(res["mark_verified"])
        self.assertEqual(res["after"][4], "X")
        self.assertFalse(bus.enabled)

        # 2) 无墨场景：画笔没出墨，视觉仍看到空盘 -> 必须中止且绝不重复落笔
        state2 = {"board": [""] * 9, "pen_present": True}
        draw_hits = []

        def on_move_dry(pos):
            if tuple(pos[j] for j in range(1, 7)) == b_down:
                draw_hits.append(1)

        bus2 = FakeBus(start, on_move=on_move_dry)

        @contextmanager
        def bus_factory2(port):
            yield bus2

        with self.assertRaisesRegex(ValueError, "禁止重复落笔"):
            fd.run_fixed_session(
                self.rig_path,
                "COM3",
                FakeView(state2),
                self._cancel(),
                lambda msg: True,
                lambda msg, b, p: None,
                mode="cell5",
                authorized=True,
                bus_factory=bus_factory2,
                robot_factory=lambda port: FakeRobot(port, start),
            )
        self.assertEqual(len(draw_hits), 1)
        self.assertFalse(bus2.enabled)

    def test_piano_win_zero_j6_writes_and_audio_separation(self):
        start = (531, 410, 698, 803, 269, 386)
        bus = FakeBus(start)
        heard_seq = iter([1, 3, 5, 8])

        @contextmanager
        def bus_factory(port):
            yield bus

        def fake_hear(press):
            press()
            return next(heard_seq)

        res = fd.run_fixed_session(
            self.rig_path,
            "COM3",
            FakeView({"board": [""] * 9}),
            self._cancel(),
            lambda msg: True,
            lambda msg, b, p: None,
            mode="piano_win",
            authorized=True,
            use_mic=True,
            bus_factory=bus_factory,
            robot_factory=lambda port: FakeRobot(port, start),
            hear_fn=fake_hear,
        )
        self.assertNotIn(6, bus.writes)
        self.assertEqual(res["keys"], [1, 3, 5, 8])
        self.assertTrue(all(r["audio_mode"] == "arm_physical" and r["synth_audio"] is False for r in res["piano_records"]))
        self.assertTrue(all(r["pitch_verified"] is True for r in res["piano_records"]))
        self.assertFalse(bus.enabled)

    def test_full_round_human_vs_ai_and_strict_vs_auto_enable(self):
        start = (531, 410, 698, 803, 269, 386)
        # 1) 默认严格模式：写保持自动上扭矩必须中止并释放
        bus_strict = FakeBus(start, auto_enable=True)

        @contextmanager
        def bf_strict(port):
            yield bus_strict

        with self.assertRaisesRegex(RobotError, "意外上扭矩"):
            fd.run_fixed_session(
                self.rig_path,
                "COM3",
                FakeView({"board": [""] * 9}),
                self._cancel(),
                lambda msg: True,
                lambda msg, b, p: None,
                mode="pen",
                authorized=True,
                accept_goal_write_enable=False,
                bus_factory=bf_strict,
                robot_factory=lambda port: FakeRobot(port, start),
            )
        self.assertFalse(bus_strict.enabled)

        # 2) 完整对局（显式 accept_goal_write_enable=True）：人下 1, 9, 2 -> 机胜
        state = {"board": [""] * 9, "pen_present": True}
        human_moves = iter([0, 8, 1])
        cell_b_downs = {
            tuple(self.rig_data["poses"][f"cell{n}_b_down"]): n - 1 for n in range(1, 10)
        }

        def on_move(pos):
            tup = tuple(pos[j] for j in range(1, 7))
            if tup in cell_b_downs:
                state["board"][cell_b_downs[tup]] = "X"

        bus_full = FakeBus(start, auto_enable=True, on_move=on_move)

        @contextmanager
        def bf_full(port):
            yield bus_full

        def confirm(msg):
            if "画一个 O" in msg:
                idx = next(human_moves)
                state["board"][idx] = "O"
            return True

        res = fd.run_fixed_session(
            self.rig_path,
            "COM3",
            FakeView(state),
            self._cancel(),
            confirm,
            lambda msg, b, p: None,
            mode="round",
            authorized=True,
            accept_goal_write_enable=True,
            use_mic=False,
            bus_factory=bf_full,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "fixed_round")
        self.assertEqual(res["result"], "X")
        self.assertEqual(res["keys"], [1, 3, 5, 8])
        self.assertTrue(res["torque_release_confirmed"])
        self.assertFalse(bus_full.enabled)

    def test_teach_init_and_single_window_fixed_rig_ui(self):
        out_rig = self.tmp_root / "init_rig.json"
        if fr.DEFAULT_OBSERVE_EVIDENCE.is_file():
            self.assertEqual(ft.main(["--rig", str(out_rig), "--init"]), 0)
            self.assertEqual(ft.main(["--rig", str(out_rig), "--status"]), 0)
        self.assertEqual(ft.main(["--rig", str(self.rig_path), "--dry-run", "round"]), 0)

        root = tk.Tk()
        root.withdraw()
        view = FakeView({"board": [""] * 9})
        desk = ChessDesk(root, view=view, fixed_rig=(self.rig_path, "COM3", "cell5", False, False))
        desk.game.board = ("O", "", "", "", "X", "", "", "", "")
        desk.refresh()
        root.update_idletasks()
        self.assertEqual(desk._rig_button_text(), "验收第 5 格短横")
        desk.close()

    def test_p0_motion_confirm_gate_and_p1_scan_recovery_and_j6_align(self):
        # 1) P0：允许只读体检但拒绝上扭矩确认 -> 绝不打开写总线
        start = (531, 410, 698, 803, 269, 384)  # J6 偏差 2 步
        bus_opened = []

        @contextmanager
        def guard_bus(port):
            bus_opened.append(port)
            yield FakeBus(start)

        prompts = []

        def deny_motion(msg):
            prompts.append(msg)
            return "只读体检" in msg

        with self.assertRaisesRegex(ValueError, "未确认上扭矩"):
            fd.run_fixed_session(
                self.rig_path,
                "COM3",
                FakeView({"board": [""] * 9}),
                self._cancel(),
                deny_motion,
                lambda msg, b, p: None,
                mode="pen",
                authorized=True,
                bus_factory=guard_bus,
                robot_factory=lambda port: FakeRobot(port, start),
            )
        self.assertFalse(bus_opened)
        self.assertEqual(len(prompts), 2)

        # 2) P1：首次观察位看不到笔座 -> 不锁存 cancel，经 scan_pen 扫视成功恢复 + J6=384 纯 J6 对齐不报混合移动
        rig_with_scan = dict(self.rig_data)
        rig_with_scan["poses"] = dict(self.rig_data["poses"], scan_pen=[560, 410, 698, 803, 269, 386])
        scan_rig_path = self.tmp_root / "scan_rig.json"
        scan_rig_path.write_text(json.dumps(rig_with_scan, indent=2), encoding="utf8")

        state = {"board": [""] * 9, "pen_present": False}
        scan_pose = tuple(rig_with_scan["poses"]["scan_pen"])

        def on_move(pos):
            cur = tuple(pos[j] for j in range(1, 7))
            state["pen_present"] = (cur == scan_pose)

        bus = FakeBus(start, on_move=on_move)

        @contextmanager
        def bf(port):
            yield bus

        res = fd.run_fixed_session(
            scan_rig_path,
            "COM3",
            FakeView(state),
            self._cancel(),
            lambda msg: True,
            lambda msg, b, p: None,
            mode="pen",
            authorized=True,
            bus_factory=bf,
            robot_factory=lambda port: FakeRobot(port, start),
        )
        self.assertEqual(res["task"], "fixed_pen")
        self.assertTrue(res["returned_pen_aligned"])
        self.assertFalse(bus.enabled)
