"""观察位 5 点视觉平面定位执行器（取放笔 / 画短横 / 井字棋对局 / 实机弹琴）。

设计原则：
1. 默认离线安全：真实执行必须显式 authorized=True (--confirm)。
2. 复用 fixed_desk 的 FixedMotion、只读预检与 _TracingSerial，保持双段式操作员确认闸与扭矩释放守卫。
3. 每次回合基于观察位相机实测的棋盘网格、笔心/轴角和 8 键像素，经 PlaneMapper 动态规划并在落盘/上扭矩前校验全部落点在工作区凸包与软件安全带内。
4. 严格禁止在确认后发生 TOCTOU 漂移；单格画横后视觉未确认新增短横绝不复落。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic
import math
import os
import numpy as np

from .arm_route import journal
from .connect_k import DEFAULT, Rules
from .chess_music import EMPTY, Game, decide_move, judge
from .chess_session import listen_press
from .commission import check_joint, checked_snapshot, open_bus
from .concert import perform
from .fixed_camera import FixedCamera
from .piece_frames import PieceFrames
from .fixed_desk import FixedMotion
from .fixed_rig import DEFAULT_RANGES, interpolate_leg
from .fixed_round import SONGS, Stroke, run_round
from .piece_colors import Choice, apply_choice
from .plane_map import (
    OBSERVE_TRIM_MAX_STEPS,
    VisualPlaneBook,
    cell_center_from_grid,
    load_visual_plane,
    normalize_plane_mode,
    plan_cell_dash,
    plan_dynamic_pen,
    plan_dynamic_piano_key,
    plan_dynamic_piece_move,
    validate_pick_trim,
    plan_victory_sweep,
    signed_axis_diff_deg,
)
from .preflight import JOINT_IDS, capture, load_ranges, save_report
from .return_view import (
    ANY_SAFE_JAW_TOL,
    CORRIDOR_TOL,
    EDGE_CLEARANCE,
    FINAL_TOL,
    MOTION_MIN_VOLTAGE_V,
    POSE,
    SMOOTH_SPEED,
    WAYPOINT_TOL,
    _TracingSerial,
    compute_smooth_duration_ms,
    diagnose_start,
    format_preflight_problem,
    plan as plan_return_entry,
    send_bus_targets,
)
from .robot import RealRobot, RobotError, check_cancel
from .stage.recipe import Point, SETTLE, beat_seconds
from .stage.teaching import MARGIN
from .strict_json import read_config

PEN_TOCTOU_PX = 8.0
PEN_TOCTOU_DEG = 5.0
PIECE_TOCTOU_PX = 20.0
BOARD_TOCTOU_PX = 15.0
PIANO_TOCTOU_PX = 6.0
OBSERVE_TRIM_DEADBAND = 3
OBSERVE_J1_TRIM_DEADBAND = 1
OBSERVE_TRIM_GAIN = 0.75
ARM_TRIM_DEADBAND = 2
PIECE_TRIM_DEADBAND = 5
ARM_TRIM_GAIN = 1.15
ARM_TRIM_MAX_STEPS = 20
ARM_TRIM_MAX_PASSES = 2
PIECE_ARM_SPEED = 220
PIECE_DOWN_SPEED = 150
PIECE_CLOSE_DURATION_MS = 950
PIECE_CLOSE_SPEED = 140
SLOW_GRIP_SPEED = 100
PIECE_ARM_STEPS_PER_SEC = 130.0
VIEW_ALIGNMENT_TOL = 4
# 严格小于 FINAL_TOL=22，覆盖远端 6 V 抬子 19 步重力静差并配合 source_lift 闭环微调拉回，超 20 步仍硬停
PIECE_ARM_TOL = 20
PIECE_LIFT_J2_MAX_POSITIVE = 21  # 仅闭爪抬起后目视复核，不扩展自动微调范围
# 吸收 J1 底座闭爪回程间隙（实测 7–8 步），仍严格要求闭爪后最终姿态距目标 <= PIECE_ARM_TOL
PIECE_CLOSURE_SHIFT_TOL = 10
# 对应 12 月 19 日和 20 日两套开合标定的实测空夹阈值。
EMPTY_CLOSE_MAX = {(495, 394): 397, (504, 397): 398}
# 闭爪进入空夹区（纸团未入爪）时的自动重试次数。每次重试前松爪回观察位并重新定位纸团。
PIECE_EMPTY_RETRY = 1


@dataclass(frozen=True)
class PieceGrip:
    """Monitor position while carrying. A stable gap is not a force measurement."""

    opened: int
    goal: int
    baseline: int

    def check(self, actual):
        # A piece can keep the fingers on the open side of the taught hold.
        # Bound this allowance by both the observed 13–14 step gap and travel.
        gap = (actual - self.goal) * (1 if self.opened > self.goal else -1)
        if not -(SETTLE + 5) <= gap <= min(16, abs(self.opened - self.goal) // 3):
            raise RobotError("piece_grip_mismatch",
                             f"夹爪 J6={actual} 超出夹持范围（目标 {self.goal}），请检查卡阻或开度")
        if abs(actual - self.baseline) > 4:
            raise RobotError("piece_grip_drift",
                             f"夹持期间 J6 从 {self.baseline} 变为 {actual}，可能滑脱，已停止")
        empty_max = EMPTY_CLOSE_MAX.get((self.opened, self.goal))
        if empty_max is not None:
            is_empty = actual <= empty_max if self.opened > self.goal else actual >= empty_max
            if is_empty:
                raise RobotError("piece_grip_empty",
                                 f"J6={actual} 已进入实测空夹区，停止搬运，请检查取子位置和高度")


def load_piece_view_reference(rig_path, book):
    """Optional measured camera pose for this exact rig. Never a servo command."""
    if book.piece_view_actual is not None:
        return book.piece_view_actual[:5]
    path = rig_path.with_suffix(".piece-view.json")
    if not path.exists():
        return None
    data, _ = read_config(path)
    if not isinstance(data, dict) or data.get("rig_identity") != book.identity:
        raise ValueError("观察帧参考与当前标定版本不一致，请复核独立的 .piece-view.json")
    pose = data.get("actual")
    if (data.get("resolution") != list(book.resolution)
            or not isinstance(pose, list) or len(pose) != 6
            or any(type(x) is not int for x in pose)):
        raise ValueError("观察帧实测姿态或分辨率无效")
    for x, nominal, (lo, hi) in zip(pose, book.observe_pose, book.ranges, strict=True):
        if not lo <= x <= hi or abs(x - nominal) > OBSERVE_TRIM_MAX_STEPS:
            raise ValueError("观察帧参考超出微调范围")
    return tuple(pose[:5])


def piano_direction(book, seen):
    """A complete row can still be outside the usable part of the wrist view."""
    if "upright_px" not in seen:
        return seen["side"]
    row = np.asarray(seen["upright_px"], dtype=float)
    if row.shape != (8,2) or not np.isfinite(row).all():
        raise ValueError("琴键坐标无效，未转向")
    w,h = book.resolution
    if np.any(row < 0) or np.any(row >= [w,h]):
        raise ValueError("琴键坐标超出画面")
    dx = float(row[:,0].mean()) - w/2
    inside = all(book.mapper.contains_pixel(px) for px in row)
    if inside and abs(dx) <= .12*w:
        return "front"
    if abs(dx) < .05*w:
        raise ValueError("琴键超出工作区且方向不明，请调整琴位")
    return "left" if dx < 0 else "right"


def piano_view_yaw(book, center, side, *, full=False):
    """Use measured image-to-base handedness, never a fixed left/right servo sign."""
    w,h = book.resolution
    x,y = center
    deadband = w*(.05 if full else .18)
    if not (0 <= x < w and 0 <= y < h and
            ((side == "left" and x <= w/2-deadband) or (side == "right" and x >= w/2+deadband))):
        raise ValueError("琴侧向不明确，未转向")
    anchors = book.anchors
    spans = [getattr(anchors[b],level)[0]-getattr(anchors[a],level)[0]
             for a,b in (("tl","tr"),("bl","br")) for level in ("up","down")]
    if min(spans) <= 0 <= max(spans):
        raise ValueError("五点标定的底座转向不一致")
    sign = 1 if (spans[0] > 0) == (side == "right") else -1
    base = book.piece_view_actual[0]
    view = book.piano_ref.view
    if view and (view[0]-base)*sign > 0:
        return view[0]
    # With only front teaching, take one bounded look toward the visible keys.
    # Use the measured horizontal scale at the middle of the workspace.
    quad = book.mapper.quad_px
    left, right = (quad[0]+quad[3])/2, (quad[1]+quad[2])/2
    mid = (left+right)/2
    if right[0] <= left[0]:
        raise ValueError("五点标定方向异常，未转向")
    fraction = min(.99,max(.01,(x-left[0])/(right[0]-left[0])))
    target = left + fraction*(right-left)
    predict = book.mapper.predict_raw_arm
    offset = round(float(predict(target,"up")[0]-predict(mid,"up")[0]))
    if offset*sign <= 4 or abs(offset) > max(map(abs,spans)) / 2:
        raise ValueError("转向超出五点标定支持范围，请用 P1 侧琴取景")
    return base + offset


def plane_timing(before, desired, *, piece_mode):
    duration = compute_smooth_duration_ms(before, desired)
    delta = max(abs(a - b) for a, b in zip(before[:5], desired[:5], strict=True))
    if not piece_mode or not delta:
        return duration, SMOOTH_SPEED
    # Preserve synchronized geometry. Budget additional time for short reversals.
    gentle = round(1000 * (delta / PIECE_ARM_STEPS_PER_SEC + 0.22))
    return max(duration, 350, min(5000, gentle)), PIECE_ARM_SPEED


class SmoothPlaneMotion(FixedMotion):
    """采用 SCS215 硬件时间同步插补与 5.2 V 运动期瞬时压降容错的平面执行器。"""

    def __init__(
        self,
        bus,
        start: tuple[int, ...],
        book: VisualPlaneBook,
        cancel: Event,
        output,
        *,
        enable_jaw: bool = False,
        accept_goal_write_enable: bool = False,
        min_voltage: float | None = MOTION_MIN_VOLTAGE_V,
        piece_mode: bool = False,
        slow_grip: bool = False,
    ):
        super().__init__(
            bus,
            start,
            book,
            cancel,
            output,
            enable_jaw=enable_jaw,
            accept_goal_write_enable=accept_goal_write_enable,
        )
        self.min_voltage = min_voltage
        self.piece_mode = piece_mode
        self.slow_grip = slow_grip
        self.close_speed = SLOW_GRIP_SPEED if slow_grip else PIECE_CLOSE_SPEED
        self.view_reference = None
        self.piece_grip = None

    def monitor_piece_grip(self, opened, goal):
        if not self.piece_mode or self.target[5] != goal or self.piece_grip is not None:
            raise RobotError("piece_grip_mismatch", "非棋子闭爪阶段，禁止建立夹持参考")
        samples = [self.stationary()[5]]
        for _ in range(2):
            self.cancel.wait(0.06)
            samples.append(self.stationary()[5])
        journal(self.output, status="piece_grip_samples", goal=goal, opened=opened, samples=samples)
        # 慢闭爪末段可能仍在收拢。仅小幅、单调收敛时原地复读，不再写目标。
        if (self.slow_grip and opened > goal and 3 < samples[0]-samples[-1] <= 5
                and samples[0] >= samples[1] >= samples[2] and samples[1]-samples[2] <= 1):
            for value in samples:
                PieceGrip(opened, goal, value).check(value)
            tail = [samples[-1]]
            for _ in range(3):
                self.cancel.wait(0.08)
                check_cancel(self.cancel)
                tail.append(self.stationary()[5])
            journal(self.output, status="piece_grip_recheck", samples=tail)
            if max(tail)-min(tail) > 3:
                raise RobotError("piece_grip_drift", "闭爪复读仍不稳定，停止抬起")
            samples = tail[1:]
        if max(samples) - min(samples) > 3:
            raise RobotError("piece_grip_drift", "闭爪回读未稳定，停止抬起")
        grip = PieceGrip(opened, goal, sorted(samples)[1])
        for value in samples:
            grip.check(value)
        self.piece_grip = grip

    def check_view(self, actual):
        if self.view_reference is not None:
            errors = tuple(a-b for a, b in zip(actual[:5], self.view_reference, strict=True))
            if max(map(abs, errors)) > VIEW_ALIGNMENT_TOL:
                raise RobotError("piece_view_mismatch", f"观察位偏离标定照片 {errors} 步，停止抓放")

    def read(self, *, deadline=None, cleanup=False):
        values = []
        for j in JOINT_IDS:
            if not cleanup:
                check_cancel(self.cancel)
                if deadline is not None and monotonic() > deadline:
                    raise RobotError("stage_timeout", "运动回读超时。")
            row = self.bus.read_joint(j)
            self.last[str(j)] = row
            v = row["voltage_v"]
            self.low = v if self.low is None else min(v, self.low)
            self.high = v if self.high is None else max(v, self.high)
            if row["id"] != j or tuple(row["internal_limits_steps"]) != self.book.limits[j - 1]:
                raise RobotError("stage_limits", "关节编号或内部限位变化。")
            check_joint(
                row,
                self.ranges,
                expected_torque=int(j in self.enabled),
                min_voltage=self.min_voltage,
            )
            values.append(row)
        if not cleanup:
            check_cancel(self.cancel)
            if deadline is not None and monotonic() > deadline:
                raise RobotError("stage_timeout", "运动回读超时。")
        positions = tuple(row["position_steps"] for row in values)
        if not cleanup and self.piece_grip is not None:
            self.piece_grip.check(positions[5])
        return positions

    def reach(self, point: Point, index: int, *, final: bool = False):
        desired = point.position
        before = self.target
        if not self.enable_jaw and desired[5] != before[5]:
            raise RobotError("jaw_locked", "空爪模式禁止写入 J6 夹爪目标")
        arm_changed = any(desired[j] != before[j] for j in range(5))
        jaw_changed = desired[5] != before[5]
        if arm_changed and jaw_changed:
            raise RobotError("mixed_jaw_move", "禁止同时移动臂体(J1–J5)和夹爪(J6)")
        self.phase = point.name
        self.stationary(tolerance=FINAL_TOL)
        if jaw_changed and self.piece_grip is not None:
            if before[5] != self.piece_grip.goal or desired[5] != self.piece_grip.opened:
                raise RobotError("piece_grip_mismatch", "持子期间只允许按原示教开度松爪")
            self.piece_grip = None
        changed = {j: desired[j - 1] for j in JOINT_IDS if before[j - 1] != desired[j - 1]}
        duration_ms, speed = plane_timing(before, desired, piece_mode=self.piece_mode)
        if self.piece_mode and point.name.endswith("to_piece_src_open"):
            duration_ms = max(duration_ms, 700)
            speed = min(speed, PIECE_DOWN_SPEED)
        elif self.piece_mode and point.name.endswith("to_piece_src_hold"):
            duration_ms = max(duration_ms, PIECE_CLOSE_DURATION_MS)
            speed = min(speed, self.close_speed)
        elif self.piece_mode and (
            point.name.endswith("to_piece_dst_lift_mid")
            or point.name.endswith("to_piece_dst_lift_top")
            or point.name.startswith("piece_dst_lift_mid_to_")
            or point.name.endswith("to_win_lift_mid")
            or point.name.endswith("to_win_lift_top")
            or point.name.startswith("win_lift_mid_to_")
        ):
            # 6 V 重载回观察位限速降流，削减起步压降，防止触发 5.1 V 电压保护
            duration_ms = max(duration_ms, 850)
            speed = min(speed, 130)
        journal(
            self.output,
            status="pending_target",
            index=index,
            phase=self.phase,
            before=before,
            target=desired,
            duration_ms=duration_ms,
            speed=speed,
        )
        check_cancel(self.cancel)
        start = monotonic()
        deadline = start + duration_ms / 1000 + 2.4
        if changed:
            send_bus_targets(self.bus, changed, duration_ms=duration_ms, speed=speed)
            for j, goal in changed.items():
                check_cancel(self.cancel)
                if self.bus.read_goal(j) != goal:
                    raise RobotError("stage_target", "目标寄存器与示教不一致。")
        tol = FINAL_TOL if final else WAYPOINT_TOL
        stable = 0
        observed = before
        while stable < 2:
            observed = self.read(deadline=deadline)
            for j, (a, x, b) in enumerate(zip(before, observed, desired, strict=True), 1):
                cmd_goal = changed.get(j, b)
                if not min(a, b, cmd_goal) - CORRIDOR_TOL <= x <= max(a, b, cmd_goal) + CORRIDOR_TOL:
                    raise RobotError("stage_corridor", f"J{j} 偏离已核对的起止区间。")
            reached = all(abs(x - b) <= tol for x, b in zip(observed, desired, strict=True))
            stable = stable + 1 if reached and monotonic() >= start + duration_ms / 1000 else 0
            if stable < 2:
                self.cancel.wait(0.08)
        self.target = desired
        journal(
            self.output,
            status="reached",
            index=index,
            phase=self.phase,
            target=desired,
            actual=observed,
            lowest_voltage_v=self.low,
            highest_voltage_v=self.high,
        )

    def trim_observe_pose(self, nominal: tuple[int, ...]) -> tuple[int, ...]:
        """在到达空爪观察位后对 J1..J5 的重力静差做一次安全带内的闭环补偿微调（不动 J6，不改写 self.target）。"""
        actual = self.stationary(tolerance=FINAL_TOL)
        changed: dict[int, int] = {}
        reference = self.view_reference or nominal[:5]
        for idx in range(5):
            j = idx + 1
            # 用相对拍照参考位的实测偏差修正原示教目标。
            precise_j1 = idx == 0 and self.piece_mode and self.view_reference is not None
            deadband = OBSERVE_J1_TRIM_DEADBAND if precise_j1 else OBSERVE_TRIM_DEADBAND
            gain = 1.0 if precise_j1 else OBSERVE_TRIM_GAIN
            err = int(actual[idx]) - int(reference[idx])
            if abs(err) <= deadband:
                continue
            trim = max(-OBSERVE_TRIM_MAX_STEPS, min(OBSERVE_TRIM_MAX_STEPS, int(round(err * gain))))
            lo, hi = self.ranges[j]
            goal = max(lo + MARGIN, min(hi - MARGIN, int(nominal[idx]) - trim))
            if goal != int(nominal[idx]):
                changed[j] = goal
        if not changed:
            self.check_view(actual)
            return actual

        self.phase = "observe_gravity_trim"
        duration_ms, speed = (420, PIECE_ARM_SPEED) if self.piece_mode else (320, SMOOTH_SPEED)
        journal(
            self.output,
            status="observe_trim_start",
            view_reference=reference,
            nominal=nominal,
            before_actual=actual,
            changed=changed,
            duration_ms=duration_ms,
            speed=speed,
        )
        check_cancel(self.cancel)
        start = monotonic()
        deadline = start + duration_ms / 1000 + 2.4
        send_bus_targets(self.bus, changed, duration_ms=duration_ms, speed=speed)
        for j, goal in changed.items():
            check_cancel(self.cancel)
            if self.bus.read_goal(j) != goal:
                raise RobotError("stage_target", "目标寄存器与示教不一致。")

        corridor_lo = [
            min(int(actual[idx]), int(nominal[idx]), int(changed.get(idx + 1, nominal[idx]))) - CORRIDOR_TOL
            for idx in range(6)
        ]
        corridor_hi = [
            max(int(actual[idx]), int(nominal[idx]), int(changed.get(idx + 1, nominal[idx]))) + CORRIDOR_TOL
            for idx in range(6)
        ]
        stable = 0
        observed = actual
        while stable < 2:
            observed = self.read(deadline=deadline)
            for j, x in enumerate(observed, 1):
                if not corridor_lo[j - 1] <= x <= corridor_hi[j - 1]:
                    raise RobotError("stage_corridor", f"J{j} 偏离已核对的起止区间。")
            reached = all(abs(x - b) <= FINAL_TOL for x, b in zip(observed, nominal, strict=True))
            stable = stable + 1 if reached and monotonic() >= start + duration_ms / 1000 else 0
            if stable < 2:
                self.cancel.wait(0.08)

        journal(
            self.output,
            status="observe_trimmed",
            view_reference=reference,
            nominal=nominal,
            before_actual=actual,
            after_actual=observed,
            changed=changed,
            lowest_voltage_v=self.low,
            highest_voltage_v=self.high,
        )
        self.check_view(observed)
        return observed

    def trim_arm_target(self, target_pose: tuple[int, ...], *, label: str = "arm_target_trim") -> tuple[int, ...]:
        """棋子模式仅在闭爪抬升后允许一轮补偿，取子和落子上方只读。"""
        actual = self.stationary(tolerance=FINAL_TOL)
        initial_errs = tuple(int(actual[idx]) - int(target_pose[idx]) for idx in range(5))
        max_err = max(map(abs, initial_errs))
        deadband = PIECE_TRIM_DEADBAND if self.piece_mode else ARM_TRIM_DEADBAND
        if self.piece_mode and label != "source_lift":
            return actual
        if max_err <= deadband or max_err > PIECE_ARM_TOL:
            return actual

        cmd = {j: int(target_pose[j - 1]) for j in range(1, 6)}
        errs = initial_errs
        duration_ms, speed = (360, PIECE_ARM_SPEED) if self.piece_mode else (320, SMOOTH_SPEED)
        passes = 1 if self.piece_mode else ARM_TRIM_MAX_PASSES
        for pass_index in range(1, passes + 1):
            changed: dict[int, int] = {}
            for j, err in enumerate(errs, 1):
                if abs(err) <= deadband:
                    continue
                nominal = int(target_pose[j - 1])
                new_goal = cmd[j] - int(round(err * ARM_TRIM_GAIN))
                offset = max(-ARM_TRIM_MAX_STEPS, min(ARM_TRIM_MAX_STEPS, new_goal - nominal))
                lo, hi = self.ranges[j]
                goal = max(lo + MARGIN, min(hi - MARGIN, nominal + offset))
                if goal != cmd[j]:
                    changed[j] = goal
            if not changed:
                break
            cmd.update(changed)

            self.phase = label
            journal(
                self.output,
                status="arm_target_trim_start",
                label=label,
                pass_index=pass_index,
                target=target_pose,
                before_actual=actual,
                changed=changed,
                duration_ms=duration_ms,
                speed=speed,
            )
            check_cancel(self.cancel)
            start = monotonic()
            deadline = start + duration_ms / 1000 + 2.4
            send_bus_targets(self.bus, changed, duration_ms=duration_ms, speed=speed)
            for j, goal in changed.items():
                check_cancel(self.cancel)
                if self.bus.read_goal(j) != goal:
                    raise RobotError("stage_target", "目标寄存器与示教不一致。")

            corridor_lo = [
                min(int(actual[idx]), int(target_pose[idx]), int(changed.get(idx + 1, target_pose[idx]))) - CORRIDOR_TOL
                for idx in range(6)
            ]
            corridor_hi = [
                max(int(actual[idx]), int(target_pose[idx]), int(changed.get(idx + 1, target_pose[idx]))) + CORRIDOR_TOL
                for idx in range(6)
            ]
            stable = 0
            prev = actual
            observed = actual
            while stable < 2:
                observed = self.read(deadline=deadline)
                for j, x in enumerate(observed, 1):
                    if not corridor_lo[j - 1] <= x <= corridor_hi[j - 1]:
                        raise RobotError("stage_corridor", f"J{j} 偏离已核对的起止区间。")
                # 仅核对臂体前 5 轴，避免持子期间 J6 合法夹持缝隙触发超时
                arm_near = all(abs(x - b) <= FINAL_TOL for x, b in zip(observed[:5], target_pose[:5], strict=True))
                settled = all(abs(x - p) <= 2 for x, p in zip(observed[:5], prev[:5], strict=True))
                prev = observed
                stable = stable + 1 if arm_near and settled and monotonic() >= start + duration_ms / 1000 else 0
                if stable < 2:
                    self.cancel.wait(0.08)

            journal(
                self.output,
                status="arm_target_trimmed",
                label=label,
                pass_index=pass_index,
                target=target_pose,
                before_actual=actual,
                after_actual=observed,
                changed=changed,
                lowest_voltage_v=self.low,
                highest_voltage_v=self.high,
            )
            actual = observed
            errs = tuple(int(actual[idx]) - int(target_pose[idx]) for idx in range(5))
            if max(map(abs, errs)) <= deadband:
                break
        return actual


class VisualPlaneAdapter:
    """实现 fixed_round.run_round(desk) 11 项协议的动态视觉平面适配器。"""

    def __init__(
        self,
        book: VisualPlaneBook,
        motion: FixedMotion,
        camera: FixedCamera,
        entry_steps: tuple[Point, ...],
        cancel: Event,
        confirm,
        notify,
        output,
        *,
        empty_jaw: int,
        pool: ThreadPoolExecutor | None = None,
        use_mic: bool = False,
        require_mic_match: bool = True,
        hear_fn=None,
    ):
        if book.mapper is None:
            raise ValueError("视觉平面标定尚未完成 5 点采集，无法构建 PlaneMapper")
        self.book = book
        self.mapper = book.mapper
        self.motion = motion
        self.camera = camera
        self.entry_steps = entry_steps
        self.cancel = cancel
        self.confirm = confirm
        self.notify = notify
        self.output = output
        self.empty_jaw = int(empty_jaw)
        self.pool = pool
        self.use_mic = bool(use_mic)
        self.require_mic_match = bool(require_mic_match)
        self.hear_fn = hear_fn or listen_press

        self.location = "start"
        self.holding = False
        self.latest_board: dict | None = None
        self._cached_marks: tuple[str, ...] | None = None
        self._cached_pen: dict | None = None
        self._cached_piano: dict | None = None
        self._planned_turn: dict | None = None
        self._active_putback: tuple[Point, ...] | None = None
        self.board_snapshot: tuple[str, ...] = ("",) * 9
        self.pending_cell: int | None = None
        self.piano_records: list[dict] = []

    def _emit_status(self, message: str):
        self.notify(message, self.board_snapshot, self.pending_cell)

    def _monitor(self, fn, *args, timeout: float = 60.0):
        """等待相机或人工确认期间持续检查 6 轴静止与电压/扭矩健康。"""
        if self.pool is None:
            self.motion.stationary()
            val = fn(*args)
            self.motion.stationary()
            return val
        future = self.pool.submit(fn, *args)
        deadline = monotonic() + timeout
        try:
            while not wait([future], timeout=0.15).done:
                check_cancel(self.cancel)
                if monotonic() > deadline:
                    raise ValueError("等待视觉或人工确认超时，已中止本局")
                self.motion.stationary()
            self.motion.stationary()
        except BaseException:
            future.cancel()
            self.cancel.set()
            raise
        try:
            return future.result()
        except ValueError:
            raise
        except BaseException:
            future.cancel()
            self.cancel.set()
            raise

    def _confirm(self, message: str, *, timeout: float = 180.0) -> bool:
        ok = self._monitor(self.confirm, message, timeout=timeout)
        accepted = ok is True
        journal(self.output, status="operator", message=message, accepted=accepted)
        return accepted

    def _board_quad_from_grid(self, grid_px) -> list[list[float]]:
        return [
            list(grid_px[0][0]),
            list(grid_px[0][3]),
            list(grid_px[3][3]),
            list(grid_px[3][0]),
        ]

    def _locate_pen(self, *, exclude_board: bool = True) -> dict:
        if self.book.pen_grasp is None:
            raise ValueError("缺少抓笔参考 pen_grasp")
        quad = self.latest_board["quad"] if (exclude_board and self.latest_board is not None) else None
        return self._monitor(
            lambda: self.camera.locate_pen_in_workspace(
                self.book.pen_grasp.search_roi_xywh,
                exclude_quad=quad,
            ),
            timeout=10.0,
        )

    def _return_to_observation(self):
        if self.holding:
            raise ValueError("持笔状态下禁止直接回到空爪观察位")
        if self.location == "start":
            self.motion.follow(self.entry_steps, label="回到空爪观察位", notify=self._emit_status)
        elif self.location == "board":
            self.motion.stationary()
        else:
            raise ValueError(f"当前位置 {self.location} 不能直接返回空爪观察位")
        self.location = "board"
        self._cached_marks = None
        self._cached_pen = None
        actual = self.motion.stationary()
        journal(
            self.output,
            status="observe_reached",
            actual=actual,
            lowest_voltage_v=self.motion.low,
        )

    # ---------- fixed_round.run_round 11 项协议接口 ----------

    def observe_empty_jaw(self) -> bool:
        if self.holding:
            return False
        self._return_to_observation()
        self._emit_status("已到达空爪观察位")
        return True

    def visible(self, area: str) -> bool:
        if self.location != "board":
            return False
        if area == "board":
            try:
                reading = self._monitor(self.camera.read_board, timeout=12.0)
                marks = tuple(reading["marks"])
                self.latest_board = {
                    "marks": marks,
                    "grid_px": reading["grid_px"],
                    "resolution": reading["resolution"],
                    "quad": self._board_quad_from_grid(reading["grid_px"]),
                }
                self._cached_marks = marks
                self.board_snapshot = marks
                return True
            except ValueError as err:
                journal(self.output, status="view_unready", area="board", reason=str(err))
                self._cached_marks = None
                return False
        if area == "pen":
            if self.book.pen_grasp is None:
                journal(self.output, status="view_unready", area="pen", reason="missing_pen_grasp")
                return False
            try:
                pen = self._locate_pen(exclude_board=True)
                self._cached_pen = pen
                return True
            except ValueError as err:
                journal(self.output, status="view_unready", area="pen", reason=str(err))
                self._cached_pen = None
                return False
        if area == "piano":
            if self.book.piano_ref is None:
                journal(self.output, status="view_unready", area="piano", reason="missing_piano_ref")
                return False
            try:
                piano = self._monitor(self.camera.read_piano, timeout=12.0)
                self._cached_piano = piano
                return True
            except ValueError as err:
                journal(self.output, status="view_unready", area="piano", reason=str(err))
                self._cached_piano = None
                return False
        return False

    def scan_j1(self, area: str) -> bool:
        # 5 点平面映射严格绑定于空爪观察位视角，禁止偏离观察位做盲扫
        return False

    def read_marks(self) -> tuple[str, ...]:
        if self._cached_marks is not None:
            marks = self._cached_marks
            self._cached_marks = None
        else:
            reading = self._monitor(self.camera.read_board, timeout=12.0)
            marks = tuple(reading["marks"])
            self.latest_board = {
                "marks": marks,
                "grid_px": reading["grid_px"],
                "resolution": reading["resolution"],
                "quad": self._board_quad_from_grid(reading["grid_px"]),
            }
        # 若已规划本回合短横轨迹且尚未落笔放回，核对最新棋盘几何未发生移动（防 TOCTOU 平移/旋转漂移）
        if not self.holding and self._planned_turn is not None and "grid_px" in self._planned_turn and self.latest_board is not None:
            if tuple(self.latest_board["resolution"]) != tuple(self._planned_turn["resolution"]):
                raise ValueError("确认后棋盘分辨率发生变化，已中止落笔")
            drift = float(
                np.linalg.norm(
                    np.asarray(self.latest_board["grid_px"], dtype=np.float64)
                    - np.asarray(self._planned_turn["grid_px"], dtype=np.float64),
                    axis=-1,
                ).max()
            )
            if drift > BOARD_TOCTOU_PX:
                raise ValueError(f"确认后棋盘网格发生移动（最大偏移 {drift:.1f} px > {BOARD_TOCTOU_PX} px），已中止落笔")
        self.board_snapshot = marks
        journal(self.output, status="board_read", marks=list(marks))
        self._emit_status("已读取九宫格")
        return marks

    def wait_for_human(self) -> bool:
        self._cached_marks = None
        self.pending_cell = None
        self._emit_status("轮到你画 O")
        accepted = self._confirm("请在纸上画一个 O 并离开运动区，完成后点击「确认并继续」", timeout=180.0)
        journal(self.output, status="human_turn_confirmed", accepted=accepted)
        return accepted

    def prepare(self, stroke: Stroke) -> bool:
        if not (0 <= stroke.cell < 9) or self.latest_board is None:
            return False
        pen = self._cached_pen
        self._cached_pen = None
        if pen is None:
            pen = self._locate_pen(exclude_board=True)
        pen_plan = plan_dynamic_pen(
            self.book,
            self.mapper,
            pen,
            empty_jaw=self.empty_jaw,
            smooth=True,
        )
        draw_path = plan_cell_dash(
            self.book,
            self.mapper,
            self.latest_board["grid_px"],
            stroke.cell,
            pen_up_hold=pen_plan["pen_up_hold"],
            width_fraction=stroke.width_fraction,
            resolution=self.latest_board["resolution"],
            smooth=True,
        )
        self._planned_turn = {
            "cell": stroke.cell,
            "pen": pen_plan,
            "draw": draw_path,
            "detected_pen": pen,
            "grid_px": self.latest_board["grid_px"],
            "resolution": self.latest_board["resolution"],
        }
        self.pending_cell = stroke.cell
        self._emit_status(f"已动态规划第 {stroke.cell + 1} 格短横与取笔轨迹")
        journal(
            self.output,
            status="stroke_prepared",
            cell=stroke.cell + 1,
            width_fraction=stroke.width_fraction,
            pickup_steps=len(pen_plan["pickup"]),
            draw_steps=len(draw_path),
            putback_steps=len(pen_plan["putback"]),
            detected_center_px=pen_plan["detected_center_px"],
            angle_delta_deg=pen_plan["angle_delta_deg"],
            j5_delta_steps=pen_plan["j5_delta_steps"],
        )
        return True

    def pen_aligned(self) -> bool:
        if self._planned_turn is None or "detected_pen" not in self._planned_turn:
            return False
        planned_det = self._planned_turn["detected_pen"]
        pen = self._cached_pen
        self._cached_pen = None
        if pen is None:
            try:
                pen = self._locate_pen(exclude_board=(self.latest_board is not None))
            except ValueError as err:
                journal(self.output, status="pen_check", ok=False, reason=str(err))
                return False

        dx = float(pen["center_px"][0]) - float(planned_det["center_px"][0])
        dy = float(pen["center_px"][1]) - float(planned_det["center_px"][1])
        dist_px = math.hypot(dx, dy)
        ang_diff = abs(signed_axis_diff_deg(float(pen["axis_deg"]), float(planned_det["axis_deg"])))
        ok = dist_px <= PEN_TOCTOU_PX and ang_diff <= PEN_TOCTOU_DEG
        detail = {
            "ok": ok,
            "center_px": pen["center_px"],
            "planned_center_px": planned_det["center_px"],
            "center_drift_px": round(dist_px, 2),
            "max_drift_px": PEN_TOCTOU_PX,
            "axis_deg": pen["axis_deg"],
            "planned_axis_deg": planned_det["axis_deg"],
            "angle_drift_deg": round(ang_diff, 2),
            "max_angle_drift_deg": PEN_TOCTOU_DEG,
        }
        journal(self.output, status="pen_check", **detail)
        if not ok:
            self._emit_status(f"笔位置在确认后发生漂移（{detail['center_drift_px']}px / {detail['angle_drift_deg']}°）")
        return ok

    def pick(self) -> bool:
        if self.holding or self.location != "board" or self._planned_turn is None:
            return False
        pen_plan = self._planned_turn["pen"]
        self.motion.follow(pen_plan["pickup"], label="视觉定位取笔", notify=self._emit_status)
        actual = self.motion.stationary()
        expected_j6 = self.book.pen_grasp.ref_pen_hold[5]
        if abs(actual[5] - expected_j6) > SETTLE + 4:
            raise RobotError("pen_grip_mismatch", f"夹爪 J6={actual[5]} 偏离夹笔目标 {expected_j6}")
        self.holding = True
        self.location = "pen_up_hold"
        self._active_putback = pen_plan["putback"]
        journal(self.output, status="pen_picked", actual=actual, lowest_voltage_v=self.motion.low)
        return True

    def draw(self, stroke: Stroke) -> bool:
        if not self.holding or self.location != "pen_up_hold" or self._planned_turn is None:
            return False
        if self._planned_turn.get("cell") != stroke.cell or not self._planned_turn.get("draw"):
            return False
        self.motion.follow(
            self._planned_turn["draw"],
            label=f"视觉定位第 {stroke.cell + 1} 格画短横",
            notify=self._emit_status,
        )
        actual = self.motion.stationary()
        journal(
            self.output,
            status="dash_drawn",
            cell=stroke.cell + 1,
            actual=actual,
            lowest_voltage_v=self.motion.low,
        )
        return True

    def put_back(self) -> bool:
        if not self.holding or self.location != "pen_up_hold" or not self._active_putback:
            return False
        self.motion.follow(self._active_putback, label="放笔回观察位", notify=self._emit_status)
        actual = self.motion.stationary()
        self.holding = False
        self.location = "board"
        self.pending_cell = None
        self._active_putback = None
        self._planned_turn = None
        self._cached_marks = None
        self._cached_pen = None
        journal(self.output, status="pen_returned", actual=actual, lowest_voltage_v=self.motion.low)
        return True

    def play_verified(self, key: int, beats: float, bpm: int) -> bool:
        if self.holding or self.location != "board":
            return False
        if self._cached_piano is None:
            if not self.visible("piano"):
                return False
        path = plan_dynamic_piano_key(
            self.book,
            self.mapper,
            self._cached_piano,
            key,
            empty_jaw=self.empty_jaw,
            smooth=True,
        )
        label = "i" if key == 8 else str(key)
        started = monotonic()

        def press_motion():
            self.motion.follow(path, label=f"视觉定位按第 {label} 键", notify=self._emit_status)

        heard = None
        if self.use_mic:
            heard = self.hear_fn(press_motion)
            pitch_ok = heard == key
        else:
            press_motion()
            pitch_ok = None

        record = {
            "audio_mode": "arm_physical",
            "synth_audio": False,
            "expected_key": key,
            "mic_enabled": self.use_mic,
            "heard_key": heard,
            "pitch_verified": pitch_ok,
            "lowest_voltage_v": self.motion.low,
        }
        self.piano_records.append(record)
        journal(self.output, status="piano_press", **record)

        if bpm > 0:
            remain = started + beats * beat_seconds(bpm) - monotonic()
            while remain > 0:
                check_cancel(self.cancel)
                self.cancel.wait(min(remain, 0.12))
                self.motion.stationary()
                remain = started + beats * beat_seconds(bpm) - monotonic()

        if self.use_mic and self.require_mic_match:
            return bool(pitch_ok)
        return True


def piece_settings(rig_path, mode):
    if mode != "piece_round":
        return p2_settings(rig_path, mode)
    # P3 独立保存验收过的取子参数，避免后续 P2 试调影响对局。
    path = Path(rig_path).with_suffix(".p3.json")
    if not path.exists():
        return Choice(), {}
    data, _ = read_config(path)
    if not isinstance(data, dict) or set(data)-{"left_j1_trim","left_hover_bias"} != {"pick_dy_px", "shorten_pct"}:
        raise ValueError("P3 取子配置需要 pick_dy_px 和 shorten_pct，可选 left_j1_trim")
    validate_pick_trim(**data)
    return Choice(), data


def p2_settings(rig_path, mode):
    """P2 单格验收专用，不改变工位标定或 P3 配色。"""
    path = Path(rig_path).with_suffix(".p2.json")
    if not mode.startswith("piece_cell") or not path.exists():
        return Choice(), {}
    data, _ = read_config(path)
    if not isinstance(data, dict) or set(data)-{"cell5_up_left_pct","place_up_left_pct","left_j1_trim","left_hover_bias","left_pick_dx_px","left_pick_dy_px"} != {"color", "pick_dy_px", "shorten_pct"}:
        raise ValueError("P2 配置需要 color、pick_dy_px、shorten_pct，可选 place_up_left_pct")
    color = data.pop("color")
    if type(color) is not str:
        raise ValueError("P2 棋子颜色应为颜色名，留空使用原标定色")
    validate_pick_trim(data["pick_dy_px"], data["shorten_pct"], data.get("left_j1_trim",0),
                       data.get("left_hover_bias"),data.get("left_pick_dx_px",0),data.get("left_pick_dy_px",0))
    if "cell5_up_left_pct" in data:
        if "place_up_left_pct" in data:
            raise ValueError("P2 新旧落点设置不能同时存在")
        data["place_up_left_pct"] = [0]*4 + [data.pop("cell5_up_left_pct")] + [0]*4
    offsets = data.get("place_up_left_pct", [0]*9)
    if (not isinstance(offsets,list) or len(offsets)!=9
            or any(type(p) is not int or not 0 <= p <= 12 for p in offsets)):
        raise ValueError("P2 落点偏移须按第 1 至 9 格填写九个 0 到 12 的整数百分比")
    return Choice(robot=color), data


def p2_place_target(center, grid, idx, pct):
    if not pct:
        return center
    row, col = divmod(idx, 3)
    # 格心到左上顶点约半格，沿该线段移动 2*pct%。
    return tuple(float(c + (v-c)*pct/50) for c,v in zip(center,grid[row][col],strict=True))


class VisualPlanePieceAdapter:
    """基于 5 点视觉平面的通用实体棋子取放、对局与终局执行器。"""

    def __init__(
        self,
        book: VisualPlaneBook,
        motion: FixedMotion,
        camera: FixedCamera,
        entry_steps: tuple[Point, ...],
        cancel: Event,
        confirm,
        notify,
        output,
        *,
        empty_jaw: int,
        pool: ThreadPoolExecutor | None = None,
        use_mic: bool = False,
        require_mic_match: bool = True,
        hear_fn=None,
        synth_perform_fn=None,
        victory_sweep=False,
        physical_ending=None,
        pick_trim=None,
        colors=Choice(),
        notify_colors=None,
        config: Rules = DEFAULT,
    ):
        if book.mapper is None:
            raise ValueError("视觉平面标定尚未完成 5 点采集，无法构建 PlaneMapper")
        if book.piece_grasp is None:
            raise ValueError("缺少棋子参考 piece_grasp，请先完成棋子参考标定")
        self.book = book
        self.mapper = book.mapper
        self.piece_grasp = book.piece_grasp
        self.workspace_quad = book.mapper.quad_px
        self.motion = motion
        self.camera = camera
        self.entry_steps = entry_steps
        self.cancel = cancel
        self.confirm = confirm
        self.notify = notify
        self.output = output
        self.empty_jaw = int(empty_jaw)
        self.pool = pool
        self.use_mic = bool(use_mic)
        self.require_mic_match = bool(require_mic_match)
        self.hear_fn = hear_fn or listen_press
        self.synth_perform_fn = synth_perform_fn or perform
        self.victory_sweep = victory_sweep
        self.physical_ending = physical_ending
        self.pick_trim = dict(pick_trim or {})
        self.place_pct = self.pick_trim.pop("place_up_left_pct", [0]*9)
        self.colors = colors
        self.profiles = (self.piece_grasp.robot_profile, *(book.piece_palette[c] for c in colors.extra))
        self.humans = (tuple(book.piece_palette[c] for c in colors.human_colors)
                       if colors.human else self.piece_grasp.human_profile)
        self.human_cells = {}
        self.preferred = 0
        self.expected_colors = {}
        self.notify_colors = notify_colors
        self.config = config

        self.location = "start"
        self.holding = False
        self.latest_board: dict | None = None
        self.board_snapshot: tuple[str, ...] = config.empty
        self.frames = None
        self.save_hover = False
        self.planned_target = None
        self.post_check_pose = None
        self.pending_cell: int | None = None
        self.piano_records: list[dict] = []

    def _emit_status(self, message: str):
        self.notify(message, self.board_snapshot, self.pending_cell)

    def _save_hover_frame(self, since):
        # Use only the current wrist stream, without waiting on a camera lock.
        view = self.camera.view
        lock = getattr(view, "ready", None)
        if lock is None or not lock.acquire(blocking=False):
            return None
        try:
            frame = view.frame if view.stamp > since else None
        finally:
            lock.release()
        if frame is not None:
            return self.frames.submit(frame, "hover")

    def _monitor(self, fn, *args, timeout: float = 60.0):
        if self.pool is None:
            self.motion.stationary()
            val = fn(*args)
            self.post_check_pose = self.motion.stationary()
            return val
        future = self.pool.submit(fn, *args)
        deadline = monotonic() + timeout
        capture = self.save_hover and self.location == "source_hover" and self.frames is not None
        since = monotonic() if capture else None
        try:
            while not wait([future], timeout=0.15).done:
                check_cancel(self.cancel)
                if monotonic() > deadline:
                    raise ValueError("等待视觉或人工确认超时，已中止本局")
                actual = self.motion.stationary()
                if capture:
                    try:
                        name = self._save_hover_frame(since)
                    except Exception:
                        capture, name = False, None
                    if name:
                        capture = False
                        journal(self.output,status="source_hover_frame",frame_requested=name,actual=actual)
            self.post_check_pose = self.motion.stationary()
        except BaseException:
            future.cancel()
            self.cancel.set()
            raise
        try:
            return future.result()
        except ValueError:
            raise
        except BaseException:
            future.cancel()
            self.cancel.set()
            raise

    def _confirm(self, message: str, *, timeout: float = 180.0) -> bool:
        ok = self._monitor(self.confirm, message, timeout=timeout)
        accepted = ok is True
        journal(self.output, status="operator", message=message, accepted=accepted)
        return accepted

    @staticmethod
    def _board_quad_from_grid(grid_px) -> list[list[float]]:
        return [
            list(grid_px[0][0]),
            list(grid_px[0][-1]),
            list(grid_px[-1][-1]),
            list(grid_px[-1][0]),
        ]

    def observe_empty_jaw(self) -> bool:
        if self.holding:
            return False
        if self.location == "start":
            self.motion.follow(self.entry_steps, label="回到空爪观察位", notify=self._emit_status)
        elif self.location == "board":
            self.motion.stationary()
        else:
            raise ValueError(f"当前位置 {self.location} 不能直接返回空爪观察位")
        self.location = "board"
        obs_nominal = self.book.observe_pose[:5] + (self.empty_jaw,)
        actual = (
            self.motion.trim_observe_pose(obs_nominal)
            if hasattr(self.motion, "trim_observe_pose")
            else self.motion.stationary()
        )
        journal(self.output, status="observe_reached", actual=actual, lowest_voltage_v=self.motion.low)
        self._emit_status("已到达空爪观察位")
        return True

    def read_board(self) -> tuple[str, ...]:
        reading = self._monitor(
            lambda: self.camera.read_piece_board(
                self.profiles,
                human_profile=self.humans, n=self.config.n,
            ),
            timeout=12.0,
        )
        if isinstance(self.motion, SmoothPlaneMotion):
            self.motion.check_view(self.post_check_pose)
        marks = tuple(reading["marks"])
        if len(marks) != self.config.n ** 2:
            raise ValueError("实物棋盘大小与当前设置不符")
        if self.colors.extra or self.colors.human_extra:
            indices = reading["color_indices"]
            for cell, expected in self.expected_colors.items():
                if marks[cell] != "X" or indices[cell] != expected:
                    raise ValueError(f"第 {cell+1} 格未确认预期的{self.colors.robot_colors[expected]}色棋子，已停止")
            visible = {}
            for i, (mark,k) in enumerate(zip(marks,indices,strict=True)):
                team = self.colors.robot_colors if mark == "X" else self.colors.human_colors
                if mark and team and k >= 0:
                    visible[i] = team[k]
            if self.colors.human_extra:
                for cell, previous in self.human_cells.items():
                    if marks[cell] != "O" or visible.get(cell) != previous:
                        raise ValueError(f"第 {cell+1} 格玩家棋子发生变化，已停止")
                self.human_cells = {i:c for i,c in visible.items() if marks[i]=="O"}
            if self.notify_colors:
                self.notify_colors(visible)
        quad = self._board_quad_from_grid(reading["grid_px"])
        if tuple(reading["resolution"]) != self.book.resolution:
            raise ValueError("棋盘分辨率与平面标定不一致")
        for corner in quad:
            self.mapper.pixel_to_st(corner)
        self.latest_board = {
            "marks": marks,
            "grid_px": reading["grid_px"],
            "resolution": reading["resolution"],
            "quad": quad,
        }
        self.board_snapshot = marks
        image = self.frames.submit(self.camera.stable_frame, "board", grid=reading["grid_px"],
                                   target=self.planned_target) if self.frames else None
        journal(self.output, status="piece_board_read", marks=list(marks), post_check_pose=self.post_check_pose,
                grid_px=reading["grid_px"], frame_requested=image, target_px=self.planned_target)
        self._emit_status(f"已读取 {self.config.label} 棋盘")
        return marks

    def locate_piece(self, *, exclude_board: bool = True) -> dict:
        quad = self.latest_board["quad"] if (exclude_board and self.latest_board is not None) else None
        reference = (self.piece_grasp.ref_center_px if isinstance(self.motion, SmoothPlaneMotion)
                     and self.motion.view_reference else None)
        try:
            det = self._monitor(
                lambda: self.camera.locate_robot_piece(
                    self.workspace_quad,
                    self.profiles,
                    exclude_quad=quad,
                    human_profile=self.humans,
                    preferred=self.preferred,
                    reference_px=reference,
                ),
                timeout=10.0,
            )
        except ValueError as exc:
            if str(exc) == "piece_missing":
                raise ValueError("未可靠识别己方棋子。停止并确认释放后，检查光照，棋子需完整放在工作区内、远离棋盘边线") from exc
            raise
        if isinstance(self.motion, SmoothPlaneMotion):
            self.motion.check_view(self.post_check_pose)
        grid = self.latest_board["grid_px"] if quad is not None else None
        image = self.frames.submit(self.camera.stable_frame, "piece", grid=grid,
                                   piece=det["center_px"], target=self.planned_target) if self.frames else None
        journal(
            self.output,
            status="piece_located",
            post_check_pose=self.post_check_pose,
            frame_requested=image,
            target_px=self.planned_target,
            color=self.colors.robot_colors[det["color_index"]] if self.colors.robot else "",
            center_px=det["center_px"],
            count=det.get("count", 1),
        )
        return det

    def confirm_piece_plan(self, plan, cell=None):
        marker = getattr(getattr(self.camera, "view", None), "set_piece_markers", None)
        target = None if cell is None else plan["dst_center_px"]
        if marker:
            marker(plan["src_center_px"], target)
        try:
            action = "开始取放验收" if cell is None else f"青叉在第 {cell + 1} 格中心"
            if self.pick_trim:
                dy, pct = self.pick_trim["pick_dy_px"], self.pick_trim["shorten_pct"]
                trial = "place_px" in plan
                if plan.get("left_weight"):
                    action += f"。左侧独立示教占 {plan['left_weight']:.0%}，请核对悬空对中"
                    if plan.get("left_dx_applied_px"):
                        action += f"。P2 左侧取子横移 {plan['left_dx_applied_px']:+g} 像素"
                    if plan.get("left_dy_applied_px"):
                        action += f"，纵移 {plan['left_dy_applied_px']:+g} 像素"
                else:
                    action += f"。抓取 y {dy:+d} 像素，下探缩短 {pct}%，闭爪速度 {SLOW_GRIP_SPEED}"
                if plan.get("source_j1_trim"):
                    action += f"。左侧取子 J1 补偿 {plan['source_j1_trim']:+d} 步"
                pct = self.place_pct[cell] if trial and cell is not None else 0
                if pct:
                    action += f"。松爪点向本格左、上各偏约 {pct}%"
                journal(self.output, status="p2_pick_trim" if trial else "p3_pick_trim", detected_px=plan["src_center_px"],
                        cell=cell+1 if cell is not None else None, place_up_left_pct=pct,
                        source_j1_trim=plan.get("source_j1_trim",0),
                        left_weight=plan.get("left_weight",0),
                        left_dx_applied_px=plan.get("left_dx_applied_px",0),
                        left_dy_applied_px=plan.get("left_dy_applied_px",0),
                        center_px=target, place_px=plan.get("place_px",target),
                        pick_px=plan["pick_px"], color=plan.get("pick_color",self.colors.robot), **self.pick_trim)
            if not self._confirm(f"核对白圈十字对准己方棋子中心，{action}。位置不对请停止，手离开后再确认"):
                raise ValueError("未确认抓取点，已停止")
        finally:
            if marker:
                marker()

    def verify_before_move(
        self,
        planned_piece: dict,
        *,
        planned_board: dict | None = None,
        exclude_board: bool = True,
    ) -> dict:
        journal(self.output, status="piece_plan", source_px=planned_piece["center_px"],
                target_px=self.planned_target, cell=None if self.pending_cell is None else self.pending_cell + 1)
        if planned_board is not None:
            before_marks = tuple(planned_board["marks"])
            before_grid = np.asarray(planned_board["grid_px"], dtype=np.float64)
            before_res = tuple(planned_board["resolution"])
            cur_marks = self.read_board()
            if cur_marks != before_marks:
                raise ValueError("确认后棋盘状态发生变化，已中止取放棋子")
            if tuple(self.latest_board["resolution"]) != before_res:
                raise ValueError("确认后棋盘分辨率发生变化，已中止取放棋子")
            drift = float(
                np.linalg.norm(
                    np.asarray(self.latest_board["grid_px"], dtype=np.float64) - before_grid,
                    axis=-1,
                ).max()
            )
            if drift > BOARD_TOCTOU_PX:
                raise ValueError(f"确认后棋盘网格发生移动（最大偏移 {drift:.1f} px > {BOARD_TOCTOU_PX} px），已中止取子")

        cur_piece = self.locate_piece(exclude_board=exclude_board)
        if cur_piece["color_index"] != planned_piece["color_index"]:
            raise ValueError("待抓棋子颜色改变，已停止取子")
        min_dist = math.dist(planned_piece["center_px"], cur_piece["center_px"])
        if min_dist > PIECE_TOCTOU_PX:
            raise ValueError(f"确认后待抓棋子位置发生移动（{min_dist:.1f} px > {PIECE_TOCTOU_PX} px），已中止取子")
        return cur_piece

    def _check_hover(self, expected, prompt, *, hover_reference=None):
        """Joint feedback cannot prove XY alignment, clearance or a successful grasp."""
        actual = self.motion.stationary()
        grip = self.motion.piece_grip
        reference = expected if grip is None else (*expected[:5], grip.baseline)
        if hover_reference is not None and hover_reference != expected:
            reference = hover_reference
            residual = [a-b for a,b in zip(actual[:5],reference[:5],strict=True)]
            prompt = f"左侧悬空 J1–5 回读偏差 {residual} 步。"+prompt
        journal(self.output, status="piece_hover_check", location=self.location,
                requested=expected, actual=actual, check_reference=reference)
        tolerances = (PIECE_ARM_TOL,) * 5 + (12,)
        loaded_lift = self.location == "grip_unverified" and grip is not None

        def within(j, delta, limit):
            if loaded_lift and j == 2 and delta > 0:
                return delta <= PIECE_LIFT_J2_MAX_POSITIVE
            return abs(delta) <= limit

        for j, (a, b, limit) in enumerate(zip(actual, reference, tolerances, strict=True), 1):
            if not within(j, a-b, limit):
                raise RobotError("piece_hover_mismatch", f"悬空位 J{j} 偏差 {a-b:+d} 步，停止抓放")
        if loaded_lift and actual[1] - reference[1] > PIECE_ARM_TOL:
            prompt = f"J2 偏差 {actual[1]-reference[1]:+d} 步，请确认搬运路径有足够净空。{prompt}"
        if not self._confirm(prompt + "。仅目视，手勿靠近；不符请停止", timeout=30.0):
            raise ValueError("未确认棋子位置或净空，停止后续动作")
        after = self.motion.stationary()
        if any(abs(a-b) > 4 or not within(j, b-goal, limit)
               for j, (a, b, goal, limit) in enumerate(zip(actual, after, reference, tolerances, strict=True), 1)):
            raise RobotError("stage_drift", "确认期间姿态漂移，停止后续动作")

    def _pick_confirmed(self, piece_plan):
        if self.holding or self.location != "board":
            raise ValueError("当前不在空爪观察位，无法取放棋子")
        pickup = piece_plan["pickup"]
        hover = piece_plan["src_hover"]
        split = next((i+1 for i, step in enumerate(pickup) if step.position == hover), None)
        if split is None:
            raise ValueError("缺少独立的抓取悬空位，已停止")
        self.motion.follow(pickup[:split], label="到待抓棋子上方", notify=self._emit_status)
        self.location = "source_hover"
        self._check_hover(hover, "确认张开的两爪正对待抓棋子、下方无遮挡，继续将下探抓取",
                          hover_reference=piece_plan.get("hover_reference"))
        hold_jaw = self.piece_grasp.ref_piece_hold[5]
        closed = next((i+1 for i, step in enumerate(pickup)
                       if i >= split and step.position[5] == hold_jaw), None)
        if closed is None or closed >= len(pickup):
            raise ValueError("缺少独立的闭爪和抬升阶段")
        self.motion.follow(pickup[split:closed-1], label="下探至棋子", notify=self._emit_status)
        # 贴近纸面棋子时严禁闭环微调挪动，避免在纸面上蹭飞轻质纸团
        down = self.motion.stationary()
        target = pickup[closed-1].position[:5]
        if any(abs(a-b) > PIECE_ARM_TOL for a, b in zip(down[:5], target, strict=True)):
            raise RobotError("piece_down_mismatch", "下探位置偏差过大，停止闭爪")
        self.motion.follow(pickup[closed-1:closed], label="闭爪", notify=self._emit_status)
        self.motion.monitor_piece_grip(hover[5], hold_jaw)
        held = self.motion.stationary()
        journal(self.output, status="piece_closure_check", down=down, held=held, requested_arm=target)
        if any(abs(a-b) > PIECE_CLOSURE_SHIFT_TOL or abs(b-goal) > PIECE_ARM_TOL
               for a, b, goal in zip(down[:5], held[:5], target, strict=True)):
            raise RobotError("piece_closure_drift", "闭爪时臂体发生偏移，停止搬运")
        self.motion.follow(pickup[closed:], label="抬起后核对棋子", notify=self._emit_status)
        actual_hold = (
            self.motion.trim_arm_target(pickup[-1].position, label="source_lift")
            if hasattr(self.motion, "trim_arm_target")
            else self.motion.stationary()
        )
        self.location = "grip_unverified"
        self._check_hover(pickup[-1].position,
                          f"J6={actual_hold[5]}，确认棋子已随夹爪抬起、离开纸面，空抓或滑动请停止")
        self.holding = True
        self.location = "piece_up_hold"
        journal(self.output, status="piece_pick_confirmed_by_operator", actual=actual_hold,
                lowest_voltage_v=self.motion.low)

    def pick_and_putback(self, piece_plan: dict) -> tuple[int, ...]:
        self._pick_confirmed(piece_plan)
        self.motion.follow(piece_plan["putback_same"], label="在原位上方松爪并回观察位", notify=self._emit_status)
        obs_nominal = self.book.observe_pose[:5] + (self.empty_jaw,)
        actual = (
            self.motion.trim_observe_pose(obs_nominal)
            if hasattr(self.motion, "trim_observe_pose")
            else self.motion.stationary()
        )
        self.holding = False
        self.location = "board"
        journal(self.output, status="piece_putback", actual=actual, lowest_voltage_v=self.motion.low)
        return actual

    def release_after_empty_grip(self, piece_plan: dict) -> None:
        """空夹后的恢复：原位张开爪到示教开度，再沿来路反向回到空爪观察位。

        只在 PieceGrip.check 抛 piece_grip_empty 后调用——此时臂体停在下探位、
        爪已闭合、motion.piece_grip 仍挂着夹持参考。
        步骤必须分开：reach() 禁止臂体与夹爪同时运动，且持子状态只允许按原示教开度松爪。
        """
        if self.holding or self.location not in ("source_hover", "grip_unverified"):
            raise ValueError(f"当前位置 {self.location} 不允许空夹恢复")
        pickup = piece_plan["pickup"]
        hover = piece_plan["src_hover"]
        split = next((i + 1 for i, step in enumerate(pickup) if step.position == hover), None)
        if split is None:
            raise ValueError("缺少独立的抓取悬空位，无法空夹恢复")
        down = self.motion.stationary()
        # 1) 原位松爪：保持 J1–J5 不动，只把 J6 写回示教张开位。
        # 空夹时 monitor_piece_grip 在 check 阶段即抛错，piece_grip 尚未建立，故不受持子松爪限制。
        open_point = Point("piece_src_reopen", tuple(down[:5]) + (hover[5],))
        self.motion.reach(open_point, 0)
        check_cancel(self.cancel)
        # 2) 臂体原路返回：沿"观察位→待抓上方"的来路反向走回观察位（此时 J6 已是张开位，不再变化）
        for step in reversed(pickup[:split]):
            check_cancel(self.cancel)
            self.motion.reach(step, 0)
        self.location = "board"
        obs_nominal = self.book.observe_pose[:5] + (self.empty_jaw,)
        actual = (
            self.motion.trim_observe_pose(obs_nominal)
            if hasattr(self.motion, "trim_observe_pose")
            else self.motion.stationary()
        )
        journal(self.output, status="piece_empty_grip_recovered", actual=actual,
                lowest_voltage_v=self.motion.low)
        self._emit_status("空夹已恢复，回到观察位")

    def pick_and_place(self, cell_idx: int, piece_plan: dict) -> tuple[int, ...]:
        place, hover = piece_plan["place"], piece_plan["dst_hover"]
        split = next((i for i, step in enumerate(place) if step.position[5] != hover[5]), None)
        if (not split or place[split-1].position != hover
                or place[split].position[:5] != hover[:5]):
            raise ValueError("落子路径必须在目标悬空位单独张爪")
        self._pick_confirmed(piece_plan)
        self.motion.follow(place[:split], label=f"到第 {cell_idx + 1} 格上方", notify=self._emit_status)
        self.location = "destination_hover"
        self._check_hover(hover, f"确认在第 {cell_idx + 1} 格正上方，张爪不会碰纸或邻子，继续将空中松爪")
        self.motion.follow(place[split:], label="悬空松爪并回观察位", notify=self._emit_status)
        obs_nominal = self.book.observe_pose[:5] + (self.empty_jaw,)
        actual = (
            self.motion.trim_observe_pose(obs_nominal)
            if hasattr(self.motion, "trim_observe_pose")
            else self.motion.stationary()
        )
        self.holding = False
        self.location = "board"
        self.pending_cell = None
        journal(
            self.output,
            status="piece_release_completed_unverified",
            cell=cell_idx + 1,
            actual=actual,
            lowest_voltage_v=self.motion.low,
        )
        return actual

    def trace_win(self, board):
        if self.holding or self.location != "board" or self.board_snapshot != board:
            raise ValueError("胜利划线需要空爪回到观察位并确认终局")
        before = self.latest_board
        line, steps = plan_victory_sweep(self.book, before, self.empty_jaw, self.config)
        label = " → ".join(map(str, line))
        self._emit_status(f"JARVIS 赢了 · {label}")
        if not self._confirm(f"空爪将沿 {label} 格上方划线并回位。请确认悬空高度能越过棋子、路径无障碍且人已离开。"):
            raise ValueError("未确认胜利划线，已停止")

        def verify():
            check_cancel(self.cancel)
            if self.read_board() != board or tuple(self.latest_board["resolution"]) != self.book.resolution:
                raise ValueError("胜局或画面分辨率改变，已停止")
            delta = np.asarray(self.latest_board["grid_px"]) - np.asarray(before["grid_px"])
            drift = float(np.linalg.norm(delta, axis=-1).max())
            if not math.isfinite(drift) or drift > BOARD_TOCTOU_PX:
                raise ValueError("胜利线棋盘位置改变，已停止")

        verify()
        check_cancel(self.cancel)
        self.location = "victory_sweep"
        journal(self.output, status="victory_sweep_start", cells=line)
        self.motion.follow(steps, label=f"胜利划线 {label}", notify=self._emit_status)
        actual = self.motion.stationary()
        check_cancel(self.cancel)
        self.location = "board"
        # 划线前已核对终局。划线可能碰动棋子，回位后不再用纸面重判胜负。
        journal(self.output, status="victory_sweep_returned", cells=line, actual=actual)
        return list(line)

    def _turn_to_piano(self, view):
        if self.holding or self.location != "board" or self.motion.piece_grip is not None:
            raise ValueError("转向侧琴前必须空爪回到棋盘观察位")

        def cue():
            try:
                seen = self._monitor(self.camera.read_piano_cue, timeout=8.0)
            except ValueError as exc:
                journal(self.output, status="piano_cue_missing", reason=str(exc))
                raise ValueError("琴方向不明确。请让一侧连续 3 个白键的红字和红边入镜，或正面露全 8 键。") from exc
            if tuple(seen["resolution"]) != self.book.resolution:
                raise ValueError("侧琴预览分辨率与标定不同")
            self.motion.check_view(self.post_check_pose)
            seen = dict(seen, side=piano_direction(self.book, seen))
            journal(self.output,status="piano_direction",**seen)
            return seen

        seen = cue()
        if seen["side"] == "front":
            if view:
                raise ValueError("已看全琴，但当前为侧琴示教。请复核摆位或重新采集正面琴位")
            return self.book
        center = seen["center_px"]
        yaw = piano_view_yaw(self.book, center, seen["side"], full="upright_px" in seen)
        direction = "左" if seen["side"] == "left" else "右"
        home = self.book.observe_pose[:5] + (self.empty_jaw,)
        turned = (yaw, *home[1:])
        interpolate_leg("board_to_piano_view",home,turned,self.book.ranges_map)
        interpolate_leg("piano_view_to_board",turned,home,self.book.ranges_map)
        if not self._confirm(f"画面{direction}侧发现琴，空爪将仅向{direction}转底座 J1 {home[0]} → {yaw}。核对方向、净空、线缆与断电准备，人离开后确认"):
            raise ValueError("未确认侧琴转向")
        again = cue()
        distance = math.dist(center,again["center_px"])
        if "upright_px" in seen:
            if "upright_px" not in again:
                raise ValueError("确认后琴键不完整，未转向")
            distance = max(distance, max(math.dist(a,b) for a,b in
                           zip(seen["upright_px"],again["upright_px"],strict=True)))
        if again["side"] != seen["side"] or not math.isfinite(distance) or distance > PIANO_TOCTOU_PX:
            raise ValueError("侧琴位置改变，未转向")
        check_cancel(self.cancel)
        journal(self.output,status="piano_cue_confirmed",side=seen["side"],center_px=center,view=turned)
        self.location = "turning_to_piano"
        self.motion.follow((Point("board_to_piano_view",turned),),label=f"向{direction}转至琴位",notify=self._emit_status)
        reference = self.book.piece_view_actual
        self.motion.view_reference = (yaw, *(view or reference)[1:5])
        self.motion.check_view(self.motion.stationary())
        self.location = "piano_view"
        # Transfer only the base rotation. The other joints and the key geometry
        # must still agree with the taught keyboard before any press.
        delta = yaw - (view or reference)[0]
        def shifted(key):
            return replace(key, up=(key.up[0]+delta,*key.up[1:]),
                           down=(key.down[0]+delta,*key.down[1:]))
        pref = self.book.piano_ref
        ref = replace(pref,left=shifted(pref.left),right=shifted(pref.right))
        return replace(self.book,observe_pose=turned,piano_ref=ref,via={})

    def play_ending(self, result: str, *, single_key=None) -> dict:
        song = SONGS[result]
        if single_key is not None:
            song = replace(song,name="单键验收",keys=(single_key,),beats=(1,))
        pref = self.book.piano_ref
        can_physical = (
            pref is not None
            and all(pref.left.key <= k <= pref.right.key for k in song.keys)
        )
        if self.physical_ending is True and not can_physical:
            raise ValueError("实体琴参考未覆盖本曲，请在 P1 标定左右琴键")
        if can_physical and self.physical_ending is not False:
            self._emit_status(f"终局《{song.name}》· 正在识别实体琴")
            if isinstance(self.motion, SmoothPlaneMotion):
                # 划线回到的是示教位，识琴前先恢复相机参考姿态。
                reference = self.motion.view_reference
                actual = self.motion.stationary()
                if reference is not None and any(abs(a-b) > VIEW_ALIGNMENT_TOL
                                                 for a,b in zip(actual[:5], reference, strict=True)):
                    self.motion.trim_observe_pose(self.book.observe_pose[:5] + (self.empty_jaw,))
            auto_view = self.book.piece_view_actual and (pref.left.key,pref.right.key)==(1,8)
            piano_book = self._turn_to_piano(pref.view) if auto_view else self.book
            turned = self.location == "piano_view"
            def read_keys():
                try:
                    reading = self._monitor(self.camera.read_piano, timeout=12.0)
                except ValueError as exc:
                    raise ValueError("未能稳定识别实体琴，请检查八个白键是否完整入镜。已停止按键。") from exc
                if isinstance(self.motion, SmoothPlaneMotion):
                    self.motion.check_view(self.post_check_pose)
                journal(self.output, status="piano_keys_seen", upright_px=reading["upright_px"],
                        resolution=reading["resolution"], turned=turned)
                if turned:
                    row = np.asarray(reading["upright_px"],dtype=float)
                    if (row.shape != (8,2) or not np.isfinite(row).all() or
                            max(math.dist(row[0],pref.left.pixel),math.dist(row[-1],pref.right.pixel)) > 12):
                        raise ValueError("已转向并找到琴，但两端与示教偏差超过 12 像素。请在 P1 用侧琴取景重教 1、8 键")
                    for px in row:
                        self.mapper.pixel_to_st(px)
                return reading

            before_piano = read_keys()
            for k in song.keys:
                plan_dynamic_piano_key(
                    piano_book,
                    self.mapper,
                    before_piano,
                    k,
                    empty_jaw=self.empty_jaw,
                    smooth=True,
                )
            title = f"曲目《{song.name}》({' '.join('i' if k == 8 else str(k) for k in song.keys)})"
            if not self._confirm(f"已识别 8 键，即将实机空爪弹琴：{title}。确认夹爪为空、散落棋子未挡住琴键和运动路径、人已离开后继续"):
                raise ValueError("未确认终局实机弹琴")
            after_piano = read_keys()
            if tuple(after_piano["resolution"]) != tuple(before_piano["resolution"]):
                raise ValueError("确认后琴画面分辨率变化，已中止弹琴")
            piano_drift = float(
                np.linalg.norm(
                    np.asarray(after_piano["upright_px"], dtype=np.float64)
                    - np.asarray(before_piano["upright_px"], dtype=np.float64),
                    axis=-1,
                ).max()
            )
            if not math.isfinite(piano_drift) or piano_drift > PIANO_TOCTOU_PX:
                raise ValueError(f"确认后琴位置发生移动（{piano_drift:.1f} px > {PIANO_TOCTOU_PX} px），已中止弹琴")
            if auto_view:
                after_piano = dict(after_piano, upright_px=np.mean(
                    [before_piano["upright_px"],after_piano["upright_px"]],axis=0).tolist())

            for key, beats in zip(song.keys, song.beats, strict=True):
                self._emit_status(f"《{song.name}》 {len(self.piano_records)+1}/{len(song.keys)} · 第 {key} 键")
                path = plan_dynamic_piano_key(
                    piano_book,
                    self.mapper,
                    after_piano,
                    key,
                    empty_jaw=self.empty_jaw,
                    smooth=True,
                )
                label = "i" if key == 8 else str(key)
                started = monotonic()

                def press_motion():
                    self.motion.follow(path, label=f"视觉定位按第 {label} 键", notify=self._emit_status)

                heard = None
                if self.use_mic:
                    heard = self.hear_fn(press_motion)
                    pitch_ok = heard == key
                else:
                    press_motion()
                    pitch_ok = None
                record = {
                    "audio_mode": "arm_physical",
                    "synth_audio": False,
                    "expected_key": key,
                    "mic_enabled": self.use_mic,
                    "heard_key": heard,
                    "pitch_verified": pitch_ok,
                    "lowest_voltage_v": self.motion.low,
                }
                self.piano_records.append(record)
                journal(self.output, status="piano_press", **record)
                remain = started + beats * beat_seconds(song.bpm) - monotonic()
                while remain > 0:
                    check_cancel(self.cancel)
                    self.cancel.wait(min(remain, 0.12))
                    self.motion.stationary()
                    remain = started + beats * beat_seconds(song.bpm) - monotonic()
                if self.use_mic and self.require_mic_match and not pitch_ok:
                    raise ValueError(f"第 {label} 键发声未通过核验")
            if turned:
                check_cancel(self.cancel)
                home = self.book.observe_pose[:5]+(self.empty_jaw,)
                self.motion.follow((Point("piano_view_to_board",home),),label="回棋盘观察位",notify=self._emit_status)
                self.motion.view_reference = self.book.piece_view_actual[:5]
                self.motion.stationary()
                self.location = "board"
                journal(self.output,status="piano_turn_returned")
            return {
                "ending_mode": "physical_piano",
                "keys": list(song.keys),
                "piano_records": list(self.piano_records),
            }

        # 用户选择电脑钢琴，或自动模式缺少覆盖整曲的琴高参考。
        self._emit_status(f"电脑播放终局曲目《{song.name}》")
        heard = self._monitor(
            lambda: self.synth_perform_fn(
                song,
                self.cancel,
                microphone=self.use_mic,
                on_start=lambda: self._emit_status(f"正在播放《{song.name}》"),
            ),
            timeout=30.0,
        )
        journal(
            self.output,
            status="ending_computer_audio",
            song=song.name,
            keys=list(song.keys),
            heard=list(heard) if heard is not None else [],
        )
        return {
            "ending_mode": "computer_audio",
            "keys": list(song.keys),
            "heard": list(heard) if heard is not None else [],
            "piano_records": [],
        }


def execute_piece_mode(adapter: VisualPlanePieceAdapter, mode: str) -> dict:
    """在 VisualPlanePieceAdapter 上执行棋子取放验收、单格落子或完整对局。"""
    mode = normalize_plane_mode(mode)
    if mode == "piece_pick":
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        exclude_quad = None
        try:
            adapter.read_board()
            if adapter.latest_board is not None:
                exclude_quad = adapter.latest_board["quad"]
        except ValueError:
            exclude_quad = None
        piece = adapter.locate_piece(exclude_board=(exclude_quad is not None))
        piece_plan = plan_dynamic_piece_move(
            adapter.book,
            adapter.mapper,
            piece,
            piece["center_px"],
            empty_jaw=adapter.empty_jaw,
            smooth=True,
        )
        adapter.confirm_piece_plan(piece_plan)
        adapter.planned_target = piece_plan["dst_center_px"]
        adapter.verify_before_move(piece, exclude_board=(exclude_quad is not None))
        adapter.pick_and_putback(piece_plan)
        returned_ok = False
        try:
            after_piece = adapter.locate_piece(exclude_board=(exclude_quad is not None))
            dx = float(after_piece["center_px"][0]) - float(piece["center_px"][0])
            dy = float(after_piece["center_px"][1]) - float(piece["center_px"][1])
            returned_ok = math.hypot(dx, dy) <= 30.0
        except ValueError:
            returned_ok = False
        return {
            "task": "plane_piece_pick",
            "detected_center_px": piece_plan["src_center_px"],
            "returned_piece_aligned": returned_ok,
        }

    if mode == "piece_cell" or mode.startswith("piece_cell"):
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        before = adapter.read_board()
        board_snapshot_info = dict(adapter.latest_board)
        if mode == "piece_cell":
            if before[4] == "":
                cell_idx = 4
            else:
                empties = [i for i, v in enumerate(before) if v == ""]
                if not empties:
                    raise ValueError("棋盘已满，请清空棋盘后重试")
                cell_idx = empties[0]
        else:
            cell_idx = int(mode[10:]) - 1
            if before[cell_idx] != "":
                raise ValueError(f"第 {cell_idx + 1} 格已有棋子/笔迹（{before[cell_idx]}），请清空该格")
        piece = adapter.locate_piece(exclude_board=True)
        target_px = cell_center_from_grid(
            adapter.book,
            adapter.mapper,
            board_snapshot_info["grid_px"],
            cell_idx,
            resolution=board_snapshot_info["resolution"],
        )
        place_px = p2_place_target(target_px, board_snapshot_info["grid_px"], cell_idx, adapter.place_pct[cell_idx])
        piece_plan = plan_dynamic_piece_move(
            adapter.book,
            adapter.mapper,
            piece,
            place_px,
            empty_jaw=adapter.empty_jaw,
            smooth=True,
            **adapter.pick_trim,
        )
        piece_plan["place_px"] = piece_plan["dst_center_px"]
        piece_plan["dst_center_px"] = [round(x, 2) for x in target_px]
        cell_num = cell_idx + 1
        adapter.planned_target = piece_plan["dst_center_px"]
        adapter.pending_cell = cell_idx
        adapter._emit_status(f"已规划取子并落于第 {cell_num} 格")
        adapter.confirm_piece_plan(piece_plan, cell_idx)
        adapter.verify_before_move(piece, planned_board=board_snapshot_info, exclude_board=True)
        adapter.pick_and_place(cell_idx, piece_plan)
        after = adapter.read_board()
        expected = tuple("X" if i == cell_idx else before[i] for i in range(9))
        if after != expected:
            raise ValueError(f"落子后视觉复核未通过（期望第 {cell_num} 格新增己方棋子，实测 {list(after)}），禁止重复落子")
        return {
            "task": "plane_piece_cell",
            "cell": cell_num,
            "before": list(before),
            "after": list(after),
            "piece_verified": True,
        }

    # piece_round：完整井字棋人机棋子对局
    if not adapter._confirm(
        f"{adapter.config.label} 棋子视觉定位完整对局：人手落子/画 O -> JARVIS 自动找己方棋子并落格 -> 终局演奏。"
        "确认清场与支撑后点击「确认并继续」"
    ):
        raise ValueError("未确认开始棋子完整对局")
    if not adapter.observe_empty_jaw():
        raise ValueError("未到达空爪观察位")
    init_board = adapter.read_board()
    if init_board != adapter.config.empty:
        occupied = "、".join(str(i+1) for i, mark in enumerate(init_board) if mark)
        raise ValueError(f"开局需要空棋盘，检测到第 {occupied} 格有棋子。请核对棋子和光照后重试。")

    game = Game(config=adapter.config)
    placed_cells: list[int] = []
    while not game.outcome[0]:
        adapter.pending_cell = None
        adapter.planned_target = None
        human = "色、".join(adapter.colors.human_colors)
        prompt = f"{human}色棋子" if human else "对方棋子或画 O（已采对方色时仅放匹配棋子）"
        adapter._emit_status("轮到你落子")
        if not adapter._confirm(f"请在棋盘放一颗{prompt} 并离开运动区，完成后点击「确认并继续」"):
            raise ValueError("未确认人已落子并离开运动区")
        human_board = adapter.read_board()
        game.observe(human_board)
        if game.outcome[0]:
            break

        cell, _ = decide_move(game.board, adapter.config)
        game.suggest(cell)
        adapter.pending_cell = cell
        board_info = dict(adapter.latest_board)
        piece = adapter.locate_piece(exclude_board=True)
        target_px = cell_center_from_grid(
            adapter.book,
            adapter.mapper,
            board_info["grid_px"],
            cell,
            resolution=board_info["resolution"], n=adapter.config.n,
        )
        piece_plan = plan_dynamic_piece_move(
            adapter.book,
            adapter.mapper,
            piece,
            target_px,
            empty_jaw=adapter.empty_jaw,
            smooth=True,
            **adapter.pick_trim,
        )
        picked = piece["color_index"]
        piece_plan["pick_color"] = adapter.colors.robot_colors[picked] if adapter.colors.robot else ""
        adapter.planned_target = piece_plan["dst_center_px"]
        color = adapter.colors.robot_colors[picked] + "色" if adapter.colors.robot else ""
        adapter._emit_status(f"JARVIS 取{color}棋子，落第 {cell + 1} 格")
        adapter.confirm_piece_plan(piece_plan, cell)
        adapter.verify_before_move(piece, planned_board=board_info, exclude_board=True)
        # 空夹重试：J6 进入实测空夹区（纸团没进爪）时，松爪回观察位、重新定位纸团再抓一次。
        # 只重试空夹；偏移/滑脱/电压等其它错误仍立即停止。最多 PIECE_EMPTY_RETRY 次。
        for attempt in range(1 + PIECE_EMPTY_RETRY):
            try:
                adapter.pick_and_place(cell, piece_plan)
                break
            except RobotError as error:
                if error.code != "piece_grip_empty" or attempt >= PIECE_EMPTY_RETRY:
                    raise
                adapter._emit_status(f"空夹（第 {attempt + 1} 次），松爪回观察位重新定位纸团")
                adapter.release_after_empty_grip(piece_plan)
                # 纸团可能被推歪，必须重新拍照定位后再规划抓取
                board_info = dict(adapter.latest_board)
                piece = adapter.locate_piece(exclude_board=True)
                target_px = cell_center_from_grid(
                    adapter.book, adapter.mapper, board_info["grid_px"], cell,
                    resolution=board_info["resolution"], n=adapter.config.n,
                )
                piece_plan = plan_dynamic_piece_move(
                    adapter.book, adapter.mapper, piece, target_px,
                    empty_jaw=adapter.empty_jaw, smooth=True, **adapter.pick_trim,
                )
                picked = piece["color_index"]
                piece_plan["pick_color"] = adapter.colors.robot_colors[picked] if adapter.colors.robot else ""
                adapter.planned_target = piece_plan["dst_center_px"]
                adapter.confirm_piece_plan(piece_plan, cell)
                adapter.verify_before_move(piece, planned_board=board_info, exclude_board=True)
        adapter.expected_colors[cell] = picked
        after = adapter.read_board()
        expected = tuple("X" if i == cell else mark for i, mark in enumerate(human_board))
        if after != expected:
            changed = [i + 1 for i, (old, new) in enumerate(zip(human_board, after, strict=True)) if old != new]
            raise ValueError(f"未确认仅第 {cell+1} 格新增己方棋子，读盘变化格 {changed}。请检查空抓、碰子或跨格，已停止")
        game.observe(after)
        adapter.preferred = (picked + 1) % len(adapter.profiles)
        placed_cells.append(cell + 1)

    result = game.outcome[0]
    swept = []
    if result == "X" and adapter.victory_sweep:
        swept = adapter.trace_win(game.board)
    check_cancel(adapter.cancel)
    ending = adapter.play_ending(result)
    if ending["ending_mode"] == "physical_piano":
        adapter.observe_empty_jaw()
    return {
        "task": "plane_piece_round",
        "n": adapter.config.n, "k": adapter.config.k,
        "colors": {"robot": list(adapter.colors.robot_colors) if adapter.colors.extra else adapter.colors.robot,
                   "human": list(adapter.colors.human_colors) if adapter.colors.human_extra else adapter.colors.human},
        "human_colors": list(adapter.colors.human_colors),
        "human_cells": {str(i+1):c for i,c in adapter.human_cells.items()},
        "robot_colors": list(adapter.colors.robot_colors),
        "placed_colors": [adapter.colors.robot_colors[k] for k in adapter.expected_colors.values()]
                         if adapter.colors.robot else [],
        "winning_line": [i + 1 for i in game.outcome[1]],
        "swept_cells": swept,
        "result": game.outcome[0],
        "moves": [i + 1 for i in game.moves],
        "verified_cells": placed_cells,
        "board": list(adapter.board_snapshot),
        **ending,
    }


def execute_plane_mode(adapter, mode: str) -> dict:
    """在已上扭矩的 VisualPlaneAdapter 或 VisualPlanePieceAdapter 上执行单项验收或完整对局。"""
    mode = normalize_plane_mode(mode)
    if isinstance(adapter, VisualPlanePieceAdapter) and mode.startswith(("key", "piano_")):
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        result = {"piano_win":"X", "piano_lose":"O", "piano_draw":"draw"}.get(mode, "X")
        out = adapter.play_ending(result, single_key=int(mode[3:]) if mode.startswith("key") else None)
        adapter.observe_empty_jaw()
        return {"task":"plane_piano", "mode":mode, **out}
    if mode.startswith("piece_"):
        if not isinstance(adapter, VisualPlanePieceAdapter):
            raise ValueError(f"模式 {mode} 需要 VisualPlanePieceAdapter")
        return execute_piece_mode(adapter, mode)

    if mode == "pen":
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        pen = adapter._locate_pen(exclude_board=False)
        pen_plan = plan_dynamic_pen(
            adapter.book,
            adapter.mapper,
            pen,
            empty_jaw=adapter.empty_jaw,
            smooth=True,
        )
        adapter._planned_turn = {"pen": pen_plan, "detected_pen": pen}
        adapter._cached_pen = None
        if not adapter._confirm(
            f"已视觉定位笔（中心 {pen_plan['detected_center_px']}，偏角 {pen_plan['angle_delta_deg']}°）。"
            f"确认清场与支撑后点击「确认并继续」开始取放笔验收"
        ):
            raise ValueError("未确认取放笔验收")
        if not adapter.pen_aligned():
            raise ValueError("确认后复核笔位置发生移动，已中止取笔")
        if not adapter.pick():
            raise ValueError("取笔未完成")
        if not adapter.put_back():
            raise ValueError("放笔未完成")
        returned_pen_ok = False
        try:
            after_pen = adapter._locate_pen(exclude_board=False)
            dx = float(after_pen["center_px"][0]) - float(pen["center_px"][0])
            dy = float(after_pen["center_px"][1]) - float(pen["center_px"][1])
            ang = abs(signed_axis_diff_deg(float(after_pen["axis_deg"]), float(pen["axis_deg"])))
            returned_pen_ok = math.hypot(dx, dy) <= 25.0 and ang <= 12.0
        except ValueError:
            returned_pen_ok = False
        return {
            "task": "plane_pen",
            "detected_center_px": pen_plan["detected_center_px"],
            "angle_delta_deg": pen_plan["angle_delta_deg"],
            "returned_pen_aligned": returned_pen_ok,
        }

    if mode == "cell" or mode.startswith("cell"):
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        before = adapter.read_marks()
        if mode == "cell":
            if before[4] == "":
                cell_idx = 4
            else:
                empties = [i for i, v in enumerate(before) if v == ""]
                if not empties:
                    raise ValueError("棋盘已满，请更换空盘或空格")
                cell_idx = empties[0]
        else:
            cell_idx = int(mode[4:]) - 1
            if before[cell_idx] != "":
                raise ValueError(f"第 {cell_idx + 1} 格已有笔迹（{before[cell_idx]}），请更换空格或空盘")
        cell_num = cell_idx + 1
        stroke = Stroke(cell_idx)
        if not adapter.prepare(stroke):
            raise ValueError(f"无法为第 {cell_num} 格动态规划短横与取笔轨迹")
        if not adapter._confirm(f"已视觉锁定第 {cell_num} 格与笔位置。确认清场后点击「确认并继续」画短横"):
            raise ValueError("未确认单格画横验收")
        if not adapter.pen_aligned():
            raise ValueError("确认后复核笔位置漂移，已中止画横")
        if adapter.read_marks() != before:
            raise ValueError("确认后棋盘状态发生变化，已中止画横")
        if not adapter.pick():
            raise ValueError("取笔失败")
        if not adapter.draw(stroke):
            raise ValueError("画横失败")
        if not adapter.put_back():
            raise ValueError("放笔失败")
        if not adapter.observe_empty_jaw():
            raise ValueError("放笔后未回到空爪观察位")
        after = adapter.read_marks()
        expected = tuple("X" if i == cell_idx else before[i] for i in range(9))
        if after != expected:
            raise ValueError(f"画横后视觉复核未通过（期望第 {cell_num} 格新增短横，实测 {list(after)}），禁止重复落笔")
        return {
            "task": "plane_cell",
            "cell": cell_num,
            "before": list(before),
            "after": list(after),
            "mark_verified": True,
        }

    if mode.startswith(("key", "piano_")):
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        if not adapter.visible("piano"):
            raise ValueError("观察位未看清 8 个白键，请让玩具琴完整入镜")
        if mode.startswith("key"):
            keys = (int(mode[3:]),)
            beats = (1,)
            bpm = 0
            title = f"单键 {'i' if keys[0] == 8 else keys[0]}"
        else:
            result_key = {"piano_win": "X", "piano_lose": "O", "piano_draw": "draw"}[mode]
            song = SONGS[result_key]
            keys, beats, bpm = song.keys, song.beats, song.bpm
            title = f"曲目《{song.name}》({' '.join('i' if k == 8 else str(k) for k in keys)})"
        # 确认前预验证全部琴键都在参考区间与工作区范围内
        before_piano = adapter._cached_piano
        for k in keys:
            plan_dynamic_piano_key(
                adapter.book,
                adapter.mapper,
                before_piano,
                k,
                empty_jaw=adapter.empty_jaw,
                smooth=True,
            )
        if not adapter._confirm(f"视觉定位空爪弹琴验收：{title}。确认夹爪为空、琴位无障碍后点击「确认并继续」"):
            raise ValueError("未确认弹琴验收")
        # 确认后强制重新识琴并校验 8 键位置未移动（防 TOCTOU）
        adapter._cached_piano = None
        if not adapter.visible("piano"):
            raise ValueError("确认后未看清 8 个白键，已中止弹琴")
        after_piano = adapter._cached_piano
        if tuple(after_piano["resolution"]) != tuple(before_piano["resolution"]):
            raise ValueError("确认后琴画面分辨率变化，已中止弹琴")
        piano_drift = float(
            np.linalg.norm(
                np.asarray(after_piano["upright_px"], dtype=np.float64)
                - np.asarray(before_piano["upright_px"], dtype=np.float64),
                axis=-1,
            ).max()
        )
        if piano_drift > PIANO_TOCTOU_PX:
            raise ValueError(f"确认后琴位置发生移动（最大偏移 {piano_drift:.1f} px > {PIANO_TOCTOU_PX} px），已中止弹琴")
        for k, b in zip(keys, beats, strict=True):
            if not adapter.play_verified(k, b, bpm):
                raise ValueError(f"第 {'i' if k == 8 else k} 键发声未通过核验")
        adapter.observe_empty_jaw()
        return {
            "task": "plane_piano",
            "mode": mode,
            "keys": list(keys),
            "piano_records": list(adapter.piano_records),
        }

    if not adapter._confirm("视觉定位完整对局：人先画 O，JARVIS 每回合自动识别棋盘与笔位置画短横，终局空爪弹琴。确认清场与支撑后继续"):
        raise ValueError("未确认开始完整对局")
    result = run_round(adapter)
    adapter.observe_empty_jaw()
    return {
        "task": "plane_round",
        **result,
        "board": list(adapter.board_snapshot),
        "piano_records": list(adapter.piano_records),
    }


def _build_plane_entry_steps(
    report: dict,
    book: VisualPlaneBook,
    ranges: dict[int, tuple[int, int]],
    digest: str,
    *,
    enable_jaw: bool,
):
    """计算从桌面任意安全静止位到空爪观察位的两段式抬臂轨迹（先抬 J2–J5，再转 J1）。"""
    obs = book.observe_pose
    port, start, limits = checked_snapshot(report, ranges, digest)
    if port != book.port:
        raise ValueError(f"当前串口 {port} 与平面标定 {book.port} 不一致")
    if limits != book.limits:
        raise ValueError("当前舵机内部限位与视觉平面标定记录不一致")
    if abs(start[5] - obs[5]) > ANY_SAFE_JAW_TOL:
        raise ValueError(
            f"当前夹爪 J6={start[5]} 与空爪观察位 {obs[5]} 偏差超过 {ANY_SAFE_JAW_TOL} 步（请确认未夹笔）"
        )

    pose_obj = None
    if port == "COM3" and POSE.is_file():
        candidate, _ = read_config(POSE)
        if tuple(candidate.get("positions", ())) == obs:
            pose_obj = candidate

    if pose_obj is not None:
        entry_plan = plan_return_entry(
            report,
            ranges,
            digest,
            pose_obj,
            near_start=True,
            allow_supported=True,
            allow_any_safe=True,
            smooth=True,
        )
        steps = list(entry_plan.steps)
        profile = entry_plan.profile
    else:
        profile, problems, _ = diagnose_start(start, ranges, obs, allow_any_safe=True)
        if profile is None:
            raise ValueError("；".join(problems))
        steps = []
        before = start
        safe_start = list(start)
        need_backoff = False
        for j in range(1, 6):
            lo, hi = ranges[j]
            val = start[j - 1]
            if val < lo + MARGIN:
                safe_start[j - 1] = lo + MARGIN
                need_backoff = True
            elif val > hi - MARGIN:
                safe_start[j - 1] = hi - MARGIN
                need_backoff = True
        if need_backoff:
            safe_tuple = tuple(safe_start)
            for j in range(1, 6):
                lo, hi = ranges[j]
                if not lo + EDGE_CLEARANCE <= before[j - 1] <= hi - EDGE_CLEARANCE:
                    raise ValueError(f"J{j} 脱边起点超出允许边界")
                if not lo + MARGIN <= safe_tuple[j - 1] <= hi - MARGIN:
                    raise ValueError(f"J{j} 脱边终点不在安全带内")
            if safe_tuple != before:
                steps.append(Point("backoff_1", safe_tuple))
            before = safe_tuple
        lifted = (before[0],) + obs[1:5] + (start[5],)
        if lifted != before:
            for j in range(1, 6):
                lo, hi = ranges[j]
                if not lo + MARGIN <= lifted[j - 1] <= hi - MARGIN:
                    raise ValueError(f"J{j} 抬臂目标超出安全带")
            steps.append(Point("lift_to_observe", lifted))
            before = lifted
        obs_keep_jaw = obs[:5] + (start[5],)
        if obs_keep_jaw != before:
            for j in range(1, 6):
                lo, hi = ranges[j]
                if not lo + MARGIN <= obs_keep_jaw[j - 1] <= hi - MARGIN:
                    raise ValueError(f"J{j} 转底盘目标超出安全带")
            steps.append(Point("yaw_to_observe", obs_keep_jaw))
        profile = "custom_lift_return"

    if enable_jaw and start[5] != obs[5]:
        leg = interpolate_leg("align_jaw", obs[:5] + (start[5],), obs, ranges)
        if leg:
            steps.append(Point("align_jaw", obs))
    return start, tuple(steps), profile


def run_plane_session(
    rig_path: Path,
    port: str,
    view,
    cancel: Event,
    confirm,
    notify,
    *,
    mode: str = "round",
    authorized: bool = False,
    accept_goal_write_enable: bool = False,
    use_mic: bool = False,
    require_mic_match: bool = True,
    ranges_path: Path = DEFAULT_RANGES,
    bus_factory=None,
    robot_factory=None,
    hear_fn=None,
    synth_perform_fn=None,
    colors: Choice = Choice(),
    victory_sweep: bool = False,
    physical_ending: bool | None = None,
    notify_colors=None,
    config: Rules = DEFAULT,
    save_piece_frames: bool = True,
) -> dict:
    """5 点视觉平面定位受控会话入口（单串口所有权 + 完整 trace/evidence）。"""
    if authorized is not True:
        raise ValueError("真机操作需要显式 --confirm 授权")
    mode = normalize_plane_mode(mode)
    port = port.upper()
    if type(victory_sweep) is not bool or not isinstance(colors, Choice):
        raise ValueError("对局选项无效")
    if not isinstance(config, Rules) or (mode != "piece_round" and config != DEFAULT):
        raise ValueError("自定义棋盘规则仅用于棋子对局")
    if mode.startswith("piece_cell"):
        if victory_sweep or colors.human or colors.extra:
            raise ValueError("P2 单格验收仅可选择一种待抓颜色")
    elif mode != "piece_round" and (colors != Choice() or victory_sweep):
        raise ValueError("语音选色和胜利划线仅用于棋子对局")
    ranges, digest = load_ranges(ranges_path)
    p2_colors, pick_trim = piece_settings(rig_path, mode)
    if mode.startswith("piece_cell") and pick_trim and not colors.robot:
        colors = p2_colors
    book = apply_choice(load_visual_plane(rig_path, ranges_path), colors)
    if physical_ending is not None:
        if mode != "piece_round" or type(physical_ending) is not bool:
            raise ValueError("终局钢琴设置仅适用于 P3 棋子对局")
        if physical_ending and (not book.piano_ref or book.piano_ref.left.key != 1 or book.piano_ref.right.key != 8):
            raise ValueError("请在 P1 保存第 1 和第 8 键的琴高参考，或选择电脑钢琴")
    if book.port != port:
        raise ValueError(f"指定串口 {port} 与平面标定 {book.port} 不一致")
    if book.mapper is None:
        raise ValueError("5 点平面标定未完成（缺少角点或中心点关节姿态），请先运行标定向导")

    side = bool(book.piano_ref and book.piano_ref.view)
    if side and mode == "round":
        raise ValueError("侧琴仅支持棋子对局与独立演奏")
    auto_piano = (book.piece_view_actual and book.piece_grasp and book.piano_ref and
                  (book.piano_ref.left.key,book.piano_ref.right.key)==(1,8))
    is_piece_mode = mode.startswith("piece_") or bool(auto_piano and mode.startswith(("key", "piano_")))
    view_reference = load_piece_view_reference(rig_path, book) if is_piece_mode else None
    enable_jaw = is_piece_mode or mode == "pen" or mode == "cell" or mode.startswith("cell") or mode == "round"
    if is_piece_mode:
        if book.piece_grasp is None:
            raise ValueError(f"模式 {mode} 缺少棋子参考 piece_grasp，请先完成棋子参考标定")
    else:
        if enable_jaw and book.pen_grasp is None:
            raise ValueError(f"模式 {mode} 缺少抓笔参考 pen_grasp，请先完成抓笔参考标定")
        if (mode.startswith(("key", "piano_")) or mode == "round") and book.piano_ref is None:
            raise ValueError(f"模式 {mode} 缺少琴高参考 piano_ref，请先标定左右两个参考键")

    log_dir = rig_path.parent / "sessions"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(f"plane-{mode}-%Y%m%d-%H%M%S-%f")
    log_path = log_dir / f"{stamp}.jsonl"
    wire_path = log_dir / f"{stamp}.wire.jsonl"

    motion = None
    adapter = None
    frames = None
    frame_stats = None

    with log_path.open("x", encoding="utf8") as log, wire_path.open("x", encoding="utf8") as trace:
        try:
            journal(
                log,
                status="configured",
                n=config.n, k=config.k,
                mode=mode,
                port=port,
                rig_identity=book.identity,
                enable_jaw=enable_jaw,
                accept_goal_write_enable=accept_goal_write_enable,
                use_mic=use_mic,
            )
            precheck_msg = f"确认 {port}、独立 6 V 供电、全程支撑、可立即断电，允许只读体检（不上扭矩）"
            if mode == "piece_round":
                precheck_msg = colors.label + "。 " + precheck_msg
                journal(log, status="round_options", robot_color=colors.robot, robot_colors=colors.robot_colors,
                        human_color=colors.human, human_colors=colors.human_colors, victory_sweep=victory_sweep)
            elif mode.startswith("piece_cell"):
                precheck_msg = f"P2 取{colors.robot or '原标定色'}棋子，" + precheck_msg
            pre_ok = confirm(precheck_msg) is True
            journal(log, status="operator", message=precheck_msg, accepted=pre_ok)
            if not pre_ok:
                raise ValueError("未确认只读预检")
            check_cancel(cancel)

            robot = robot_factory(port) if robot_factory is not None else RealRobot(port)
            report = capture(robot, ranges, digest)
            journal(log, status="preflight", report=report)
            if report.get("status") != "readings_ok":
                raise ValueError(format_preflight_problem(report))

            start, entry_steps, entry_profile = _build_plane_entry_steps(
                report, book, ranges, digest, enable_jaw=enable_jaw
            )
            empty_jaw = book.observe_pose[5] if enable_jaw else start[5]
            journal(
                log,
                status="planned",
                mode=mode,
                entry_profile=entry_profile,
                entry_steps=len(entry_steps),
                start=list(start),
                observe_pose=list(book.observe_pose),
                view_reference=view_reference,
                empty_jaw=empty_jaw,
            )
            check_cancel(cancel)

            motion_msg = (
                f"只读预检通过（视觉平面模式 {mode}，{port}，起点 {list(start)} -> 观察位 {list(book.observe_pose)}，"
                f"入场 {entry_profile}/{len(entry_steps)} 步，{'写目标自动使能' if accept_goal_write_enable else '严格模式'}）。"
                f"即将上扭矩并移动机械臂，请确认清场、支撑与独立断电就绪后继续"
            )
            if view_reference:
                motion_msg = f"观察微调对准拍照实测 J1–5 {list(view_reference)}。请确认装配未变。" + motion_msg
            motion_ok = confirm(motion_msg) is True
            journal(log, status="operator", message=motion_msg, accepted=motion_ok)
            if not motion_ok:
                raise ValueError("未确认上扭矩及启动运动")
            check_cancel(cancel)

            open_ctx = bus_factory(port) if bus_factory is not None else open_bus(port)
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                with open_ctx as bus:
                    original_serial = getattr(bus, "_serial", None)
                    tracer = None
                    if original_serial is not None:
                        tracer = _TracingSerial(original_serial, trace)
                        bus._serial = tracer
                    try:
                        motion = SmoothPlaneMotion(
                            bus,
                            start,
                            book,
                            cancel,
                            log,
                            piece_mode=is_piece_mode,
                            slow_grip=mode.startswith("piece_cell") or (mode=="piece_round" and bool(pick_trim)),
                            enable_jaw=enable_jaw,
                            accept_goal_write_enable=accept_goal_write_enable,
                        )
                        motion.view_reference = view_reference
                        camera = FixedCamera(view, cancel)
                        if is_piece_mode:
                            adapter = VisualPlanePieceAdapter(
                                book,
                                motion,
                                camera,
                                entry_steps,
                                cancel,
                                confirm,
                                notify,
                                log,
                                empty_jaw=empty_jaw,
                                pool=pool,
                                use_mic=use_mic,
                                require_mic_match=require_mic_match,
                                hear_fn=hear_fn,
                                synth_perform_fn=synth_perform_fn,
                                colors=colors,
                                victory_sweep=victory_sweep,
                                physical_ending=physical_ending,
                                pick_trim=pick_trim,
                                notify_colors=notify_colors, config=config,
                            )
                            if save_piece_frames and os.getenv("JARVIS_PIECE_FRAMES", "1") != "0":
                                try:
                                    frames = PieceFrames(log_path, adapter.workspace_quad)
                                    camera.keep_stable_frame = True
                                    adapter.frames = frames
                                    adapter.save_hover = mode.startswith("piece_cell")
                                except Exception:
                                    frame_stats = {"unavailable": True}
                        else:
                            adapter = VisualPlaneAdapter(
                                book,
                                motion,
                                camera,
                                entry_steps,
                                cancel,
                                confirm,
                                notify,
                                log,
                                empty_jaw=empty_jaw,
                                pool=pool,
                                use_mic=use_mic,
                                require_mic_match=require_mic_match,
                                hear_fn=hear_fn,
                            )
                        try:
                            motion.start()
                            result = execute_plane_mode(adapter, mode)
                        finally:
                            if tracer is not None:
                                tracer.cleanup = True
                            motion.release()
                        after_release = motion.read(cleanup=True)
                        if tracer is not None and tracer.failed:
                            raise RobotError("trace_io", "释放已核对，但串口原始帧记录不完整")
                    finally:
                        if original_serial is not None:
                            bus._serial = original_serial
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                if frames is not None:
                    try:
                        frame_stats = frames.finish()
                    except Exception:
                        frame_stats = {"unavailable": True}

            evidence = {
                "version": 1,
                "kind": "visual_plane_evidence",
                "mode": mode,
                "port": port,
                "rig_identity": book.identity,
                "software_ranges_sha256": digest,
                "start_position": list(start),
                "position_after_release": list(after_release),
                "torque_release_confirmed": motion.released,
                "voltage_warning_frames": getattr(motion.bus, "voltage_warning_frames", {}),
                "piece_frames": frame_stats,
                "lowest_voltage_v": motion.low,
                "highest_voltage_v": motion.high,
                "log_file": log_path.name,
                "wire_trace": wire_path.name if wire_path.stat().st_size > 0 else None,
                "result": result,
            }
            ev_path = log_dir / f"{stamp}-evidence.json"
            save_report(ev_path, evidence)
            journal(
                log,
                status="completed",
                released=motion.released,
                voltage_warning_frames=evidence["voltage_warning_frames"],
                piece_frames=frame_stats,
                position_after_release=list(after_release),
                lowest_voltage_v=motion.low,
                highest_voltage_v=motion.high,
                evidence_file=ev_path.name,
                **result,
            )
            return dict(result, evidence_file=ev_path.name, torque_release_confirmed=motion.released)
        except BaseException as error:
            journal(
                log,
                status="failed",
                mode=mode,
                port=port,
                rig_identity=book.identity,
                code=getattr(error, "code", type(error).__name__),
                message=str(error),
                phase=motion.phase if motion else "setup",
                target=list(motion.target) if motion else None,
                step_index=motion.step_index if motion else 0,
                hold_torque=motion.hold_torque if motion else {},
                hold_goals=motion.hold_goals if motion else {},
                hold_readback=motion.hold_readback if motion else {},
                auto_enabled=sorted(motion.auto_enabled) if motion else [],
                last_hold_joint=motion.last_hold_joint if motion else None,
                last=motion.last if motion else {},
                holding=adapter.holding if adapter else False,
                location=adapter.location if adapter else "start",
                piano_records=list(adapter.piano_records) if adapter else [],
                torque_release_confirmed=motion.released if motion else None,
                pending=sorted(motion.pending_release) if motion else [],
                voltage_warning_frames=getattr(motion.bus, "voltage_warning_frames", {}) if motion else {},
                piece_frames=frame_stats,
                lowest_voltage_v=motion.low if motion else None,
                highest_voltage_v=motion.high if motion else None,
            )
            if motion and motion.pending_release:
                raise RobotError("stage_release", "扭矩释放未确认，请保持支撑并立即独立断电。") from error
            raise
