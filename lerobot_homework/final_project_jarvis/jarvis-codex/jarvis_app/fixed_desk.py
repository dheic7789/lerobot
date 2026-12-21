"""固定工位（空爪观察 -> 取放笔 -> 画短横 -> 井字棋对局 -> 终局弹琴）真实/仿真统一执行器。

设计原则：
1. 默认支持离线/仿真测试，不打开真实串口或相机；真实执行必须显式 authorized=True (--confirm)。
2. 沿用默认严格模式（写保持目标后扭矩!=0立即中止并释放），仅在显式开启 accept_goal_write_enable 时
   按 SCS/SCSCL 文档路径并逐轴核对目标、位置、限位、电压、扭矩与最终释放。
3. 所有异常、Esc 取消、窗口关闭或相机断流，均确保逆序逐轴释放扭矩并写结构化日志与原始帧 trace。
4. 机械臂真实按琴与电脑合成音严格分开记录，绝不混写。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic

from .arm_route import journal
from .chess_session import listen_press
from .commission import DURATION_MS, SPEED, check_joint, checked_snapshot, open_bus
from .fixed_camera import FixedCamera
from .fixed_rig import (
    DEFAULT_RANGES,
    FixedRigBook,
    FixedRoutes,
    check_pen_alignment,
    compile_fixed_routes,
    load_fixed_rig,
    normalize_mode,
)
from .fixed_round import SONGS, Stroke, run_round
from .preflight import JOINT_IDS, capture, load_ranges, save_report
from .return_view import (
    CORRIDOR_TOL,
    FINAL_TOL,
    HOLD_JITTER_TOL,
    POSE,
    WAYPOINT_TOL,
    _TracingSerial,
    format_preflight_problem,
    plan as plan_return_entry,
)
from .robot import RealRobot, RobotError, check_cancel
from .stage.recipe import Point, SETTLE, beat_seconds
from .stage.supervised import _Motion
from .strict_json import read_config


class _EntryBook:
    """供 FixedMotion 启动使用的只读起点包装，保持 _Motion.at('park') 契约。"""

    def __init__(self, start: tuple[int, ...], book: FixedRigBook):
        self._start = start
        self.limits = book.limits
        self.ranges = book.ranges

    def at(self, name: str) -> tuple[int, ...]:
        if name != "park":
            raise ValueError("仅支持从起点进入固定工位会话")
        return self._start


class FixedMotion(_Motion):
    """支持空爪零写 J6（enable_jaw=False）与取放笔受控 J6（enable_jaw=True）的受控执行器。"""

    def __init__(
        self,
        bus,
        start: tuple[int, ...],
        book: FixedRigBook,
        cancel: Event,
        output,
        *,
        enable_jaw: bool = False,
        accept_goal_write_enable: bool = False,
    ):
        super().__init__(bus, _EntryBook(start, book), cancel, output)
        self.enable_jaw = bool(enable_jaw)
        self.active_joints = JOINT_IDS if self.enable_jaw else range(1, 6)
        self.accept_goal_write_enable = bool(accept_goal_write_enable)
        self.hold_goals: dict[str, int] = {}
        self.hold_readback: dict[str, dict] = {}
        self.auto_enabled: set[int] = set()
        self.step_index = 0

    def start(self):
        self.stationary(exact=True)
        self.phase = "hold_current"
        for j in self.active_joints:
            check_cancel(self.cancel)
            self.pending_release.add(j)
            self.released = False
            self.last_hold_joint = j
            value = self.target[j - 1]
            self.hold_goals[str(j)] = value
            self.bus.set_goal(j, value)
            torque = self.bus.read_torque(j)
            self.hold_torque[str(j)] = torque
            if torque != 0:
                if not (torque == 1 and self.accept_goal_write_enable):
                    raise RobotError("stage_hold", f"J{j} 写保持位置时意外上扭矩，已中止")
                goal = self.bus.read_goal(j)
                if goal != value:
                    self.hold_readback[str(j)] = {"goal_written": value, "goal_readback": goal}
                    raise RobotError("stage_hold", "保持目标回读不符")
                row = self.bus.read_joint(j)
                self.last[str(j)] = row
                self.hold_readback[str(j)] = {
                    "goal_written": value,
                    "goal_readback": value,
                    "joint": row,
                }
                if row["id"] != j or abs(row["position_steps"] - value) > HOLD_JITTER_TOL:
                    raise RobotError("stage_hold", f"J{j} 写保持后位置变化，已中止")
                if tuple(row["internal_limits_steps"]) != self.book.limits[j - 1]:
                    raise RobotError("stage_hold", f"J{j} 写保持后内部限位变化")
                check_joint(row, self.ranges, expected_torque=1)
                self.enabled.add(j)
                self.auto_enabled.add(j)
                continue
            if self.bus.read_goal(j) != value:
                raise RobotError("stage_hold", "保持目标回读不符")
        self.stationary(exact=True)
        self.phase = "enable"
        for j in self.active_joints:
            check_cancel(self.cancel)
            if self.bus.read_goal(j) != self.target[j - 1]:
                raise RobotError("stage_hold", "使能前目标变化")
            check_cancel(self.cancel)
            if j in self.enabled:
                if self.bus.read_torque(j) != 1:
                    raise RobotError("stage_torque", "未能核对扭矩状态。")
            else:
                self.released = False
                self.enabled.add(j)
                self.bus.set_torque(j, True)
                if self.bus.read_torque(j) != 1:
                    raise RobotError("stage_torque", "未能核对扭矩状态。")
            self.stationary()
        journal(
            self.output,
            status="holding",
            position=self.target,
            enable_jaw=self.enable_jaw,
            hold_torque=self.hold_torque,
            accept_goal_write_enable=self.accept_goal_write_enable,
            auto_enabled=sorted(self.auto_enabled),
            lowest_voltage_v=self.low,
        )

    def stationary(self, *, exact=False, cleanup=False, tolerance=None, anchor=None):
        actual = self.read(cleanup=cleanup)
        ref = self.target if anchor is None else anchor
        tol = HOLD_JITTER_TOL if exact else (FINAL_TOL if tolerance is None else tolerance)
        if any(abs(a - b) > tol for a, b in zip(actual, ref, strict=True)):
            raise RobotError("stage_drift", "当前位置偏离已核对的目标，已中止后续动作。")
        return actual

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
        changed = {j: desired[j - 1] for j in JOINT_IDS if before[j - 1] != desired[j - 1]}
        journal(
            self.output,
            status="pending_target",
            index=index,
            phase=self.phase,
            before=before,
            target=desired,
            duration_ms=DURATION_MS,
            speed=SPEED,
        )
        check_cancel(self.cancel)
        start = monotonic()
        deadline = start + DURATION_MS / 1000 + (2.4 if final else 1.8)
        if changed:
            self.bus.set_taught_targets(changed)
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
                if not min(a, b) - CORRIDOR_TOL <= x <= max(a, b) + CORRIDOR_TOL:
                    raise RobotError("stage_corridor", f"J{j} 偏离已核对的起止区间。")
            reached = all(abs(x - b) <= tol for x, b in zip(observed, desired, strict=True))
            stable = stable + 1 if reached and monotonic() >= start + DURATION_MS / 1000 else 0
            if stable < 2:
                self.cancel.wait(0.05)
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

    def follow(self, points: tuple[Point, ...], *, label: str = "", notify=None):
        total = len(points)
        for idx, pt in enumerate(points, 1):
            check_cancel(self.cancel)
            self.step_index += 1
            if notify and label:
                notify(f"{label}  {idx}/{total}")
            self.reach(pt, self.step_index, final=(idx == total))


class FixedDeskAdapter:
    """实现 fixed_round.run_round(desk) 契约的固定工位桌面适配器。"""

    def __init__(
        self,
        book: FixedRigBook,
        routes: FixedRoutes,
        motion: FixedMotion,
        camera: FixedCamera,
        entry_steps: tuple[Point, ...],
        cancel: Event,
        confirm,
        notify,
        output,
        *,
        view=None,
        pool: ThreadPoolExecutor | None = None,
        use_mic: bool = False,
        require_mic_match: bool = True,
        hear_fn=None,
    ):
        self.book = book
        self.routes = routes
        self.motion = motion
        self.camera = camera
        self.entry_steps = entry_steps
        self.cancel = cancel
        self.confirm = confirm
        self.notify = notify
        self.output = output
        self.view = view
        self.pool = pool
        self.use_mic = bool(use_mic)
        self.require_mic_match = bool(require_mic_match)
        self.hear_fn = hear_fn or listen_press

        self.location = "start"
        self.holding = False
        self._cached_board: tuple[str, ...] | None = None
        self._cached_pen: dict | None = None
        self.board_snapshot: tuple[str, ...] = ("",) * 9
        self.pending_cell: int | None = None
        self.piano_records: list[dict] = []

    def _emit_status(self, message: str):
        self.notify(message, self.board_snapshot, self.pending_cell)

    def _monitor(self, fn, *args, timeout: float = 60.0):
        """在等待相机或人工确认期间，持续由主会话线程守卫 6 轴静止与电压/扭矩健康。

        仅超时、运动/监控错误、显式取消或任务尚未结束时触发 cancel；
        已完成任务的普通 ValueError（例如首次视角看不到笔座需要扫视）绝不锁存 cancel。
        """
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
            self.cancel.set()
            raise
        try:
            return future.result()
        except ValueError:
            raise
        except BaseException:
            self.cancel.set()
            raise

    def _confirm(self, message: str, *, timeout: float = 180.0) -> bool:
        """统一经 _monitor 守卫的人工确认并记录 operator 审计行。"""
        ok = self._monitor(self.confirm, message, timeout=timeout)
        accepted = ok is True
        journal(self.output, status="operator", message=message, accepted=accepted)
        return accepted

    def _return_to_observation(self):
        if self.holding:
            raise ValueError("持笔状态下禁止直接进入空爪观察位")
        if self.location == "start":
            self.motion.follow(self.entry_steps, label="回到空爪观察位", notify=self._emit_status)
        elif self.location == "scan_pen":
            self.motion.follow(self.routes.scan_back["pen"], label="从笔座扫视回观察位", notify=self._emit_status)
        elif self.location == "scan_piano":
            self.motion.follow(self.routes.scan_back["piano"], label="从琴位扫视回观察位", notify=self._emit_status)
        elif self.location == "piano":
            self.motion.follow(self.routes.from_piano, label="从琴位回观察位", notify=self._emit_status)
        elif self.location == "board":
            self.motion.stationary()
        else:
            raise ValueError(f"当前位置 {self.location} 不能直接返回空爪观察位")
        self.location = "board"
        self._cached_board = None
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
        if area == "board":
            try:
                marks = self._monitor(self.camera.read_marks, timeout=12.0)
                self._cached_board = tuple(marks)
                self.board_snapshot = self._cached_board
                return True
            except ValueError as err:
                journal(self.output, status="view_unready", area="board", reason=str(err))
                self._cached_board = None
                return False
        if area == "pen":
            if self.book.pen_ref is None:
                journal(self.output, status="view_unready", area="pen", reason="missing_pen_ref")
                return False
            try:
                pen = self._monitor(self.camera.locate_pen, self.book.pen_ref.roi_xywh, timeout=10.0)
                self._cached_pen = pen
                return True
            except ValueError as err:
                journal(self.output, status="view_unready", area="pen", reason=str(err))
                self._cached_pen = None
                return False
        if area == "piano":
            if self.location not in ("piano", "scan_piano"):
                return False
            if self.view is not None and hasattr(self.view, "piano"):
                try:
                    self._monitor(self.view.piano, self.cancel, timeout=8.0)
                    return True
                except ValueError as err:
                    journal(self.output, status="view_unready", area="piano", reason=str(err))
                    return False
            return self.location == "piano"
        return False

    def scan_j1(self, area: str) -> bool:
        if self.holding:
            return False
        if area in self.routes.scan_to:
            if self.location != "board":
                self._return_to_observation()
            self.motion.follow(self.routes.scan_to[area], label=f"扫视 {area}", notify=self._emit_status)
            self.location = f"scan_{area}"
            self._cached_board = None
            self._cached_pen = None
            journal(self.output, status="scanned", area=area, actual=self.motion.stationary())
            return True
        if area == "piano" and self.routes.to_piano:
            if self.location != "board":
                self._return_to_observation()
            self.motion.follow(self.routes.to_piano, label="空爪转向琴", notify=self._emit_status)
            self.location = "piano"
            journal(self.output, status="piano_reached", actual=self.motion.stationary())
            return True
        return False

    def read_marks(self) -> tuple[str, ...]:
        if self._cached_board is not None:
            marks = self._cached_board
            self._cached_board = None
        else:
            marks = tuple(self._monitor(self.camera.read_marks, timeout=12.0))
        self.board_snapshot = marks
        journal(self.output, status="board_read", marks=list(marks))
        self._emit_status("已读取九宫格")
        return marks

    def wait_for_human(self) -> bool:
        self._cached_board = None
        self.pending_cell = None
        self._emit_status("轮到你画 O")
        accepted = self._confirm("请在纸上画一个 O 并离开运动区，完成后点击「确认并继续」", timeout=180.0)
        journal(self.output, status="human_turn_confirmed", accepted=accepted)
        return accepted

    def prepare(self, stroke: Stroke) -> bool:
        if not (0 <= stroke.cell < 9):
            return False
        path = self.routes.draws[stroke.cell]
        if not path:
            return False
        self.pending_cell = stroke.cell
        self._emit_status(f"已核对第 {stroke.cell + 1} 格短横路径")
        journal(
            self.output,
            status="stroke_prepared",
            cell=stroke.cell + 1,
            width_fraction=stroke.width_fraction,
            steps=len(path),
        )
        return True

    def pen_aligned(self) -> bool:
        if self.book.pen_ref is None:
            return False
        pen = self._cached_pen
        self._cached_pen = None
        if pen is None:
            try:
                pen = self._monitor(self.camera.locate_pen, self.book.pen_ref.roi_xywh, timeout=10.0)
            except ValueError as err:
                journal(self.output, status="pen_check", ok=False, reason=str(err))
                return False
        ok, detail = check_pen_alignment(pen, self.book.pen_ref)
        journal(self.output, status="pen_check", **detail)
        if not ok:
            self._emit_status(
                f"笔座未对齐（偏心 {detail['center_error_px']}px / 偏角 {detail['angle_error_deg']}°）"
            )
        return ok

    def pick(self) -> bool:
        if self.holding or not self.routes.pickup:
            return False
        if self.location == "scan_pen":
            self._return_to_observation()
        if self.location != "board":
            return False
        self.motion.follow(self.routes.pickup, label="取笔", notify=self._emit_status)
        actual = self.motion.stationary()
        expected_j6 = self.book.at("pen_hold")[5]
        if abs(actual[5] - expected_j6) > SETTLE + 4:
            raise RobotError("pen_grip_mismatch", f"夹爪 J6={actual[5]} 偏离夹笔目标 {expected_j6}")
        self.holding = True
        self.location = "pen_up_hold"
        journal(self.output, status="pen_picked", actual=actual, lowest_voltage_v=self.motion.low)
        return True

    def draw(self, stroke: Stroke) -> bool:
        if not self.holding or self.location != "pen_up_hold":
            return False
        path = self.routes.draws[stroke.cell]
        if not path:
            return False
        self.motion.follow(path, label=f"第 {stroke.cell + 1} 格画短横", notify=self._emit_status)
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
        if not self.holding or self.location != "pen_up_hold" or not self.routes.putback:
            return False
        self.motion.follow(self.routes.putback, label="放笔回观察位", notify=self._emit_status)
        actual = self.motion.stationary()
        self.holding = False
        self.location = "board"
        self.pending_cell = None
        self._cached_board = None
        self._cached_pen = None
        journal(self.output, status="pen_returned", actual=actual, lowest_voltage_v=self.motion.low)
        return True

    def play_verified(self, key: int, beats: float, bpm: int) -> bool:
        if self.holding or key not in self.routes.keys:
            return False
        if self.location != "piano":
            if self.location != "board":
                self._return_to_observation()
            self.motion.follow(self.routes.to_piano, label="空爪转向琴", notify=self._emit_status)
            self.location = "piano"
        label = "i" if key == 8 else str(key)
        started = monotonic()

        def press_motion():
            self.motion.follow(self.routes.keys[key], label=f"按第 {label} 键", notify=self._emit_status)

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

        # 节拍等待期间继续监控静止与电压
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


def _retarget_routes_jaw(routes: FixedRoutes, jaw: int) -> FixedRoutes:
    """空爪模式下保持所有轨迹点的 J6 等于当前实测值，确保全程 J6 零写入且不触发混合移动拦截。"""
    def fix(pts: tuple[Point, ...]) -> tuple[Point, ...]:
        return tuple(Point(p.name, p.position[:5] + (jaw,)) for p in pts)

    return FixedRoutes(
        mode=routes.mode,
        observe_pose=routes.observe_pose[:5] + (jaw,),
        pickup=routes.pickup,
        putback=routes.putback,
        draws=routes.draws,
        to_piano=fix(routes.to_piano),
        from_piano=fix(routes.from_piano),
        keys={k: fix(v) for k, v in routes.keys.items()},
        scan_to={k: fix(v) for k, v in routes.scan_to.items()},
        scan_back={k: fix(v) for k, v in routes.scan_back.items()},
    )


def _build_entry_steps(
    report: dict,
    book: FixedRigBook,
    ranges: dict[int, tuple[int, int]],
    digest: str,
    *,
    enable_jaw: bool,
):
    """计算从当前支撑起点到空爪观察位的安全过渡轨迹（复用 return_view 的脱边保护）。"""
    obs = book.at("board_view_empty")
    port, start, limits = checked_snapshot(report, ranges, digest)
    if port != book.port:
        raise ValueError(f"当前串口 {port} 与示教表 {book.port} 不一致")
    if limits != book.limits:
        raise ValueError("当前舵机内部限位与固定工位示教记录不一致")
    if abs(start[5] - obs[5]) > 3:
        raise ValueError(f"当前夹爪 J6={start[5]} 与空爪观察位 {obs[5]} 偏差超过 3 步")

    # 若观察位与 16:18 默认观察位一致且串口为 COM3，直接复用 return_view.plan 的脱边走廊
    pose_obj = None
    if port == "COM3" and POSE.is_file():
        candidate, _ = read_config(POSE)
        if tuple(candidate.get("positions", ())) == obs:
            pose_obj = candidate
    if pose_obj is not None:
        entry_plan = plan_return_entry(
            report, ranges, digest, pose_obj, near_start=True, allow_supported=True
        )
        steps = list(entry_plan.steps)
        profile = entry_plan.profile
    else:
        from .fixed_rig import interpolate_leg

        steps = list(interpolate_leg("start_to_observe", start, obs[:5] + (start[5],), ranges))
        profile = "custom_observe"

    # 若 enable_jaw=True 且当前 J6 与示教 obs[5] 有 1-3 步微小偏差，在到达观察位后追加纯 J6 对齐步，
    # 防止后续 pickup 首步出现臂体与夹爪同时变化而触发 mixed_jaw_move。
    if enable_jaw and start[5] != obs[5]:
        steps.append(Point("align_jaw", obs))
    return start, tuple(steps), profile


def execute_fixed_mode(
    adapter: FixedDeskAdapter,
    mode: str,
) -> dict:
    """在已上扭矩的 FixedDeskAdapter 上执行指定模式（单项验收或完整对局）。"""
    mode = normalize_mode(mode)

    if mode == "pen":
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        if not adapter.visible("pen"):
            if not (adapter.scan_j1("pen") and adapter.visible("pen")):
                raise ValueError("当前视角与扫视位均未看到笔座中的笔")
        if not adapter.pen_aligned():
            raise ValueError("取笔前笔杆未对齐参考笔座")
        if not adapter._confirm("已确认笔座对齐。确认清场与支撑后点击「确认并继续」开始取放笔验收"):
            raise ValueError("未确认取放笔验收")
        # 确认后立即复核笔座对齐，防止等待期间笔被碰动（TOCTOU 防护）
        if not adapter.pen_aligned():
            raise ValueError("确认后复核笔座未对齐，已中止取笔")
        if not adapter.pick():
            raise ValueError("取笔未完成")
        if not adapter.put_back():
            raise ValueError("放笔未完成")
        # 放笔回到观察位后复核笔是否已稳妥放回笔座，无论结果均保证退回空爪观察位
        returned_pen_ok = False
        try:
            if adapter.visible("pen") or (adapter.scan_j1("pen") and adapter.visible("pen")):
                returned_pen_ok = adapter.pen_aligned()
        finally:
            if adapter.location == "scan_pen" and not adapter.cancel.is_set():
                adapter.observe_empty_jaw()
        return {
            "task": "fixed_pen",
            "returned_pen_aligned": returned_pen_ok,
        }

    if mode.startswith("cell"):
        cell_num = int(mode[4:])
        cell_idx = cell_num - 1
        stroke = Stroke(cell_idx)
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
        before = adapter.read_marks()
        if before[cell_idx] != "":
            raise ValueError(f"第 {cell_num} 格已有笔迹（{before[cell_idx]}），请更换空格或空盘")
        if not adapter.prepare(stroke):
            raise ValueError(f"缺少第 {cell_num} 格短横路径")
        if not adapter.visible("pen"):
            if not (adapter.scan_j1("pen") and adapter.visible("pen")):
                raise ValueError("未看到笔座中的笔")
        if not adapter.pen_aligned():
            raise ValueError("取笔前笔杆未对齐参考笔座")
        if not adapter._confirm(f"确认第 {cell_num} 格为空、笔座就绪、清场后点击「确认并继续」画短横"):
            raise ValueError("未确认单格画横验收")
        # 确认后复核笔座与棋盘，防止等待期间变化（TOCTOU 防护）
        if not adapter.pen_aligned():
            raise ValueError("确认后复核笔座未对齐，已中止画横")
        if adapter.location == "scan_pen":
            adapter.observe_empty_jaw()
        if adapter.read_marks() != before:
            raise ValueError("确认后棋盘状态发生变化，已中止画横")
        if not adapter.pick():
            raise ValueError("取笔失败")
        if not adapter.draw(stroke):
            raise ValueError("画横未完成")
        if not adapter.put_back():
            raise ValueError("放笔失败")
        if not adapter.observe_empty_jaw():
            raise ValueError("放笔后未回到空爪观察位")
        # 画后视觉复核：只允许目标格新增一个 "X"（短横），未见笔画绝不重复落笔！
        after = adapter.read_marks()
        expected = tuple("X" if i == cell_idx else before[i] for i in range(9))
        verified = after == expected
        if not verified:
            raise ValueError(f"画横后视觉复核未通过（期望第 {cell_num} 格新增短横，实测 {list(after)}），禁止重复落笔")
        return {
            "task": "fixed_cell",
            "cell": cell_num,
            "before": list(before),
            "after": list(after),
            "mark_verified": True,
        }

    if mode.startswith(("key", "piano_")):
        if not adapter.observe_empty_jaw():
            raise ValueError("未到达空爪观察位")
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
        if not adapter._confirm(f"空爪弹琴验收：{title}。确认夹爪为空、琴位无障碍后点击「确认并继续」"):
            raise ValueError("未确认弹琴验收")
        for k, b in zip(keys, beats, strict=True):
            if not adapter.play_verified(k, b, bpm):
                raise ValueError(f"第 {'i' if k == 8 else k} 键发声未通过核验")
        adapter.observe_empty_jaw()
        return {
            "task": "fixed_piano",
            "mode": mode,
            "keys": list(keys),
            "piano_records": list(adapter.piano_records),
        }

    # 完整井字棋对局 + 终局弹琴
    if not adapter._confirm("完整对局：人先画 O，JARVIS 每回合取笔画短横并放笔，终局空爪弹琴。确认清场与支撑后继续"):
        raise ValueError("未确认开始完整对局")
    result = run_round(adapter)
    adapter.observe_empty_jaw()
    return {
        "task": "fixed_round",
        **result,
        "board": list(adapter.board_snapshot),
        "piano_records": list(adapter.piano_records),
    }


def run_fixed_session(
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
) -> dict:
    """单串口所有权的完整受控真机/仿真会话入口。"""
    if authorized is not True:
        raise ValueError("真机操作需要显式 --confirm 授权")
    mode = normalize_mode(mode)
    port = port.upper()
    ranges, digest = load_ranges(ranges_path)
    book = load_fixed_rig(rig_path, ranges_path)
    if book.port != port:
        raise ValueError(f"指定串口 {port} 与固定工位示教 {book.port} 不一致")
    enable_jaw = mode == "pen" or mode.startswith("cell") or mode == "round"
    if enable_jaw and book.pen_ref is None:
        raise ValueError(f"模式 {mode} 缺少笔座参考 pen_ref，请先运行 fixed_teach --pen-ref 标定")
    routes = compile_fixed_routes(book, mode=mode)

    log_dir = rig_path.parent / "sessions"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(f"fixed-{mode}-%Y%m%d-%H%M%S-%f")
    log_path = log_dir / f"{stamp}.jsonl"
    wire_path = log_dir / f"{stamp}.wire.jsonl"

    motion = None
    adapter = None

    with log_path.open("x", encoding="utf8") as log, wire_path.open("x", encoding="utf8") as trace:
        try:
            journal(
                log,
                status="configured",
                mode=mode,
                port=port,
                rig_identity=book.identity,
                enable_jaw=enable_jaw,
                accept_goal_write_enable=accept_goal_write_enable,
                use_mic=use_mic,
            )
            precheck_msg = f"确认 {port}、独立 6 V 供电、全程支撑、可立即断电，允许只读体检（不上扭矩）"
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

            start, entry_steps, entry_profile = _build_entry_steps(
                report, book, ranges, digest, enable_jaw=enable_jaw
            )
            if not enable_jaw and start[5] != routes.observe_pose[5]:
                routes = _retarget_routes_jaw(routes, start[5])
            journal(
                log,
                status="planned",
                mode=mode,
                entry_profile=entry_profile,
                entry_steps=len(entry_steps),
                start=list(start),
                observe_pose=list(routes.observe_pose),
            )
            check_cancel(cancel)
            # P0 知情授权闸：只读预检与路径规划后、真正打开写总线并上扭矩前，必须独立确认动作授权！
            motion_msg = (
                f"只读预检通过（模式 {mode}，{port}，起点 {list(start)} -> 观察位 {list(routes.observe_pose)}，"
                f"入场 {entry_profile}/{len(entry_steps)} 步，{'写目标自动使能' if accept_goal_write_enable else '严格模式'}）。"
                f"即将上扭矩并移动机械臂，请确认清场、支撑与独立断电就绪后继续"
            )
            motion_ok = confirm(motion_msg) is True
            journal(log, status="operator", message=motion_msg, accepted=motion_ok)
            if not motion_ok:
                raise ValueError("未确认上扭矩及启动运动")
            check_cancel(cancel)

            open_ctx = bus_factory(port) if bus_factory is not None else open_bus(port)
            with ThreadPoolExecutor(max_workers=1) as pool, open_ctx as bus:
                original_serial = getattr(bus, "_serial", None)
                tracer = None
                if original_serial is not None:
                    tracer = _TracingSerial(original_serial, trace)
                    bus._serial = tracer
                try:
                    motion = FixedMotion(
                        bus,
                        start,
                        book,
                        cancel,
                        log,
                        enable_jaw=enable_jaw,
                        accept_goal_write_enable=accept_goal_write_enable,
                    )
                    camera = FixedCamera(view, cancel)
                    adapter = FixedDeskAdapter(
                        book,
                        routes,
                        motion,
                        camera,
                        entry_steps,
                        cancel,
                        confirm,
                        notify,
                        log,
                        view=view,
                        pool=pool,
                        use_mic=use_mic,
                        require_mic_match=require_mic_match,
                        hear_fn=hear_fn,
                    )
                    try:
                        motion.start()
                        result = execute_fixed_mode(adapter, mode)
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

            evidence = {
                "version": 1,
                "kind": "fixed_desk_evidence",
                "mode": mode,
                "port": port,
                "rig_identity": book.identity,
                "software_ranges_sha256": digest,
                "start_position": list(start),
                "position_after_release": list(after_release),
                "torque_release_confirmed": motion.released,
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
                lowest_voltage_v=motion.low if motion else None,
                highest_voltage_v=motion.high if motion else None,
            )
            if motion and motion.pending_release:
                raise RobotError("stage_release", "扭矩释放未确认，请保持支撑并立即独立断电。") from error
            raise
