"""One empty-jaw return from the reviewed supported start. Default is offline."""
import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import inspect
from math import ceil
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

from .arm_route import journal
from .commission import DURATION_MS, SPEED, check_joint, checked_snapshot, open_bus
from .preflight import JOINT_IDS, capture, load_ranges
from .robot import RealRobot, RobotError, check_cancel
from .stage.recipe import Point
from .stage.supervised import _Motion
from .stage.teaching import MARGIN
from .strict_json import read_config

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/'runtime/chess-rig/observations'
POSE = LOG/'board_view_empty-20261217-161854-407989.json'
START = LOG/'return-preflight-20261217-162344-889518.json'
NEAR_START = LOG/'return-preflight-20261217-170219-378023.json'
RANGES = ROOT.parent/'期末作业-弹钢琴/config/joint_ranges.json'
POSE_HASH = 'bbce11f6718d71d53deda0ab0010ccbfeed7a6aa7d5a470dd27c070a59df19a5'
RANGE_HASH = '514e5009248d4bb5e5c4854656030648cdf2a79479c80578da593cbe00397164'
ARM = range(1,6)
HOLD_SECONDS = 15
LEGACY_ANCHOR = (530, 363, 925, 718, 269, 386)
TARGET_POSE = (531, 410, 698, 803, 269, 386)
PLANE_RIG = LOG.parent/'visual_plane.json'
# 距软件硬边界至少留 2 步才允许脱边起步；仅在目标严格位于安全带内侧时生效，绝不放宽 joint_ranges.json。
EDGE_CLEARANCE = 2
EDGE_STEP_MAX = 12
ANY_SAFE_JAW_TOL = 12
# 静置与写保持阶段的硬件电位器量化抖动容差（约 0.9°）；绝不放宽软件/内部限位、电压、扭矩或运动走廊检查。
HOLD_JITTER_TOL = 3
ISSUE_LABELS = {
    'voltage_outside_window': '电压超出 5.5–7.4 V 窗口',
    'torque_not_off': '扭矩未关闭（须为 0）',
    'invalid_internal_limits': '内部限位无效',
    'position_outside_internal_limits': '位置超出舵机内部限位',
    'software_range_outside_internal_limits': '软件范围超出内部限位',
    'position_outside_software_range': '位置超出软件安全范围',
}


@dataclass(frozen=True)
class ReturnPlan:
    start: tuple
    limits: tuple
    ranges: tuple
    steps: tuple
    profile: str = 'legacy'
    note: str = ''

    def at(self, name):
        if name != 'park':
            raise ValueError('仅支持空爪观察位')
        return self.start


def inputs():
    ranges, digest = load_ranges(RANGES)
    if PLANE_RIG.exists():
        plane, _ = read_config(PLANE_RIG)
        if plane.get('observe_request') and (
                plane['observe_request'] != POSE.name or plane.get('observe_pose') != list(TARGET_POSE)):
            raise ValueError('观察位来源与已复读的示教记录不符，禁止使用预检起点回位')
    pose, raw = read_config(POSE)
    if digest != RANGE_HASH or sha256(raw).hexdigest() != POSE_HASH:
        raise ValueError('范围或观察记录已变化，停止回位')
    return ranges, digest, pose


def format_preflight_problem(report):
    """把只读体检失败或告警格式化为按轴可读的中文说明。"""
    if not isinstance(report, dict):
        return '只读体检结果格式异常，请检查串口与供电'
    status = report.get('status')
    if status == 'read_failed':
        err = report.get('error') or {}
        code = err.get('code', 'read_failed')
        msg = err.get('message') or '舵机回读失败'
        if code == 'real_io':
            return f'串口通信失败（{msg}）：请确认 COM3 连接且无其他窗口占用'
        return f'总线回读失败（{msg}）：请检查独立 6 V 供电与舵机线缆'
    rows = {
        row.get('id'): row
        for row in (report.get('snapshot') or {}).get('joints', [])
        if isinstance(row, dict)
    }
    issues = report.get('issues') or []
    if issues:
        parts = []
        for item in issues:
            jid = item.get('joint_id')
            code = item.get('code', 'unknown')
            label = ISSUE_LABELS.get(code, code)
            row = rows.get(jid)
            if row is not None:
                if code == 'voltage_outside_window':
                    label = f'{label}（实测 {row.get("voltage_v")} V）'
                elif code == 'torque_not_off':
                    label = f'{label}（实测 {row.get("torque_register")}）'
                elif code == 'position_outside_software_range':
                    bounds = (report.get('software_ranges_steps') or {}).get(jid) or (
                        report.get('software_ranges_steps') or {}
                    ).get(str(jid))
                    label = f'{label}（当前 {row.get("position_steps")}，允许 {bounds}）'
            parts.append(f'J{jid} {label}')
        return '只读预检未通过：' + '；'.join(parts)
    return f'只读状态异常：{status}'


def supported_bounds(ranges, target=TARGET_POSE, legacy=LEGACY_ANCHOR):
    """返回已核对的常用支撑回位包络（基于 16:18 观察位与 16:23 旧支撑位推导，绝不超出软件范围）。"""
    bounds = {}
    for j in range(1, 7):
        lo, hi = ranges[j]
        g = target[j - 1]
        leg = legacy[j - 1]
        if j == 6:
            bounds[j] = (max(lo, g - 3), min(hi, g + 3))
        elif j in (1, 5):
            bounds[j] = (max(lo + EDGE_CLEARANCE, g - 60), min(hi - EDGE_CLEARANCE, g + 60))
        elif j == 2:
            # 覆盖旧支撑 363 与观察位 410 及支撑浮动，拒收倒地姿态（如 141）
            bounds[j] = (max(lo + EDGE_CLEARANCE, min(leg, g) - 20),
                         min(hi - EDGE_CLEARANCE, max(leg, g) + 60))
        elif j == 3:
            # 覆盖观察位附近至旧支撑 925 的抬肘走廊，拒收 1014 等越界/过折姿态
            bounds[j] = (max(lo + EDGE_CLEARANCE, min(leg, g) - 60),
                         min(hi - EDGE_CLEARANCE, max(leg, g) + 20))
        elif j == 4:
            # 覆盖旧支撑 718、观察位 803 与腕部自然垂落（保留至少 2 步软件余量）
            bounds[j] = (max(lo + EDGE_CLEARANCE, min(leg, g) - 20),
                         min(hi - EDGE_CLEARANCE, max(leg, g) + 60))
    return bounds


def diagnose_start(point, ranges, target=TARGET_POSE, *, allow_supported=False, allow_any_safe=False):
    """检查当前六轴起点是否符合近观察位、常用支撑或任意安全位两段回位区，返回 (profile, problems, notes)。"""
    near_problems = []
    for j, (value, goal) in enumerate(zip(point, target, strict=True), 1):
        lo, hi = ranges[j]
        span = 60 if j in ARM else 3
        pad = MARGIN if j in ARM else 0
        low, high = max(lo + pad, goal - span), min(hi - pad, goal + span)
        if not low <= value <= high:
            if j in ARM and not lo + pad <= value <= hi - pad:
                near_problems.append(f'J{j}={value}（距软件边界不足 {pad} 步，安全带 {lo+pad}–{hi-pad}）')
            else:
                near_problems.append(f'J{j}={value}（近观察位需 {low}–{high}，目标 {goal}）')
    if not near_problems:
        return 'near', [], ['近观察位']
    if not allow_supported and not allow_any_safe:
        return None, near_problems, []

    if allow_supported:
        corridor = supported_bounds(ranges, target)
        problems = []
        notes = []
        for j, (value, goal) in enumerate(zip(point, target, strict=True), 1):
            lo, hi = ranges[j]
            c_lo, c_hi = corridor[j]
            if j == 6:
                if not c_lo <= value <= c_hi:
                    problems.append(f'J6={value}（空爪开度需 {c_lo}–{c_hi}，目标 {goal}）')
                continue
            if value < lo + EDGE_CLEARANCE:
                problems.append(f'J{j}={value}（贴近下限 {lo}，请轻托至 {c_lo}–{c_hi}）')
                continue
            if value > hi - EDGE_CLEARANCE:
                problems.append(f'J{j}={value}（贴近上限 {hi}，腕/臂可能顶住结构，请轻托至 {c_lo}–{c_hi}）')
                continue
            if not c_lo <= value <= c_hi:
                direction = '向上托高/增大' if value < c_lo else '回收到'
                problems.append(f'J{j}={value}（超出常用支撑区，请{direction} {c_lo}–{c_hi}，目标 {goal}）')
                continue
            if value < lo + MARGIN:
                if goal < lo + MARGIN:
                    problems.append(f'J{j}={value}（贴近下限且目标不在安全带内）')
                else:
                    notes.append(f'J{j} 先脱边 {value}→{lo+MARGIN}')
            elif value > hi - MARGIN:
                if goal > hi - MARGIN:
                    problems.append(f'J{j}={value}（贴近上限且目标不在安全带内）')
                else:
                    notes.append(f'J{j} 先脱边 {value}→{hi-MARGIN}')
        if not problems:
            return 'supported', [], (notes or ['常用支撑过渡'])
        if not allow_any_safe:
            return None, problems, []

    any_problems = []
    any_notes = ['先原位抬臂离开桌面，再高空转底盘']
    for j, (value, goal) in enumerate(zip(point, target, strict=True), 1):
        lo, hi = ranges[j]
        if j == 6:
            if not (lo <= value <= hi and abs(value - goal) <= ANY_SAFE_JAW_TOL):
                any_problems.append(
                    f'J6={value}（空爪开度需在目标 {goal} ± {ANY_SAFE_JAW_TOL} 步内且不夹物）'
                )
            continue
        if value < lo + EDGE_CLEARANCE:
            any_problems.append(f'J{j}={value}（贴近下限 {lo}，请轻托离开边界至少 {EDGE_CLEARANCE} 步）')
            continue
        if value > hi - EDGE_CLEARANCE:
            any_problems.append(f'J{j}={value}（贴近上限 {hi}，请轻托离开边界至少 {EDGE_CLEARANCE} 步）')
            continue
        if value < lo + MARGIN:
            if goal < lo + MARGIN:
                any_problems.append(f'J{j}={value}（贴近下限且目标不在安全带内）')
            else:
                any_notes.append(f'J{j} 先脱边 {value}→{lo+MARGIN}')
        elif value > hi - MARGIN:
            if goal > hi - MARGIN:
                any_problems.append(f'J{j}={value}（贴近上限且目标不在安全带内）')
            else:
                any_notes.append(f'J{j} 先脱边 {value}→{hi-MARGIN}')
    if any_problems:
        return None, any_problems, []
    return 'lift_return', [], any_notes


def _smoothstep_leg(prefix, before, end, ranges, steps):
    max_delta = max(abs(x - y) for x, y in zip(before, end))
    count = ceil(max_delta * 1.5 / 16) if max_delta else 0
    curve_start = before
    for i in range(1, count + 1):
        u = i / count
        t = u * u * (3 - 2 * u)
        values = tuple(round(a + (b - a) * t) for a, b in zip(curve_start, end))
        for j in ARM:
            lo, hi = ranges[j]
            a, b = before[j - 1], values[j - 1]
            if min(a, b) < lo + MARGIN or max(a, b) > hi - MARGIN or abs(a - b) > 16:
                raise ValueError(f'J{j} 路径超出范围或增量过大')
        if values != before:
            steps.append(Point(f'{prefix}_{i}', values))
        before = values
    return before


def plan(report, ranges, digest, pose, *, near_start=False, reference=None,
         allow_supported=False, allow_any_safe=False, smooth=False):
    port, start, limits = checked_snapshot(report, ranges, digest)
    target = tuple(pose['positions'])
    if (target != TARGET_POSE or pose['name'] != 'board_view_empty'
            or pose['status'] != 'stable_read_only' or len(pose['samples']) < 3):
        raise ValueError('空爪姿态记录不匹配，禁止使用截图或预检起点')
    for sample in pose['samples'][-3:]:
        rows = sample['snapshot']['joints']
        if (sample['port'] != port or tuple(j['position_steps'] for j in rows) != target
                or tuple(tuple(j['internal_limits_steps']) for j in rows) != limits):
            raise ValueError('示教复读或内部限位不一致')

    anchor = LEGACY_ANCHOR
    profile = 'legacy'
    note = '旧支撑位'
    if near_start or allow_supported or allow_any_safe:
        anchor = start if reference is None else reference
        profile, problems, notes = diagnose_start(
            start, ranges, target, allow_supported=allow_supported, allow_any_safe=allow_any_safe
        )
        if profile is None:
            raise ValueError('；'.join(problems))
        note = '，'.join(notes)
    if port != 'COM3' or max(abs(x-y) for x,y in zip(start,anchor)) > 3:
        raise ValueError('起点与核对过的支撑姿态相差超过 3 步，未启动')

    # J6 is monitored only. Use the actual jaw opening throughout.
    end = target[:5] + start[5:]
    steps = []
    before = start

    # 阶段 1（支撑/任意安全位且某轴处于距硬边界 2..7 步的缓冲带时）：先单调退回安全带 [lo+MARGIN, hi-MARGIN]
    if profile in ('supported', 'lift_return'):
        safe_start = list(start)
        need_backoff = False
        for j in ARM:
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
            if smooth:
                for j in ARM:
                    lo, hi = ranges[j]
                    if not lo + EDGE_CLEARANCE <= before[j - 1] <= hi - EDGE_CLEARANCE:
                        raise ValueError(f'J{j} 脱边起点超出允许边界')
                    if not lo + MARGIN <= safe_tuple[j - 1] <= hi - MARGIN:
                        raise ValueError(f'J{j} 脱边终点不在安全带内')
                if safe_tuple != before:
                    steps.append(Point('backoff_1', safe_tuple))
                before = safe_tuple
            else:
                backoff_count = ceil(max(abs(a - b) for a, b in zip(before, safe_tuple)) / EDGE_STEP_MAX)
                for i in range(1, backoff_count + 1):
                    u = i / backoff_count
                    values = tuple(round(a + (b - a) * u) for a, b in zip(before, safe_tuple))
                    for j in ARM:
                        lo, hi = ranges[j]
                        a, b = before[j - 1], values[j - 1]
                        if (min(a, b) < lo + EDGE_CLEARANCE or max(a, b) > hi - EDGE_CLEARANCE
                                or abs(a - b) > EDGE_STEP_MAX):
                            raise ValueError(f'J{j} 脱边过渡超出范围或增量过大')
                    if values != before:
                        steps.append(Point(f'backoff_{i}', values))
                    before = values

    # 阶段 2：任意安全位采用「先固定底盘抬起 J2–J5，再高空转 J1」；smooth=True 时由舵机硬件时间插补一次到位
    if smooth:
        def check_band(pt):
            for j in ARM:
                lo, hi = ranges[j]
                if not lo + MARGIN <= pt[j - 1] <= hi - MARGIN:
                    raise ValueError(f'J{j} 目标超出安全带')

        if profile == 'lift_return':
            lifted = (before[0],) + end[1:]
            if lifted != before:
                check_band(before)
                check_band(lifted)
                steps.append(Point('lift_1', lifted))
                before = lifted
            if end != before:
                check_band(before)
                check_band(end)
                steps.append(Point('yaw_1', end))
        elif end != before:
            check_band(before)
            check_band(end)
            steps.append(Point('view_1', end))
    elif profile == 'lift_return':
        lifted = (before[0],) + end[1:]
        if lifted != before:
            before = _smoothstep_leg('lift', before, lifted, ranges, steps)
        if end != before:
            before = _smoothstep_leg('yaw', before, end, ranges, steps)
    else:
        _smoothstep_leg('view', before, end, ranges, steps)
    return ReturnPlan(start, limits, tuple(ranges[j] for j in range(1, 7)), tuple(steps),
                      profile=profile, note=note)


class _TracingSerial:
    """Record raw serial bytes for the empty-return path only.

    The shared CommissionBus driver is not modified.  A proxy is installed on
    the instance's ``_serial`` attribute only while this one return runs, so the
    saved trace can distinguish a real torque-switch change from a reply/frame
    parsing anomaly on the next on-site attempt.
    """

    def __init__(self, inner, output):
        self._inner = inner
        self._output = output
        self._sequence = 0
        self.failed = False
        self.cleanup = False

    def _emit(self, operation, data=b'', size=None):
        if self.failed:
            return
        self._sequence += 1
        item = {'seq': self._sequence, 't': round(monotonic(), 6),
                'op': operation, 'hex': bytes(data).hex(), 'n': len(data)}
        if size is not None:
            item['read_size'] = size
        try:
            self._output.write(json.dumps(item, ensure_ascii=False) + '\n')
            self._output.flush()
        except Exception as exc:
            # Disable this sink before propagating. Cleanup must still be able
            # to send every release and read every torque register.
            self.failed = True
            if not self.cleanup:
                raise RobotError('trace_io','串口记录中断，停止回位') from exc

    def write(self, data):
        written = self._inner.write(data)
        self._emit('tx', data[:written] if written else b'')
        return written

    def read(self, size=1, *args, **kwargs):
        data = self._inner.read(size, *args, **kwargs)
        self._emit('rx', data or b'', size)
        return data

    def reset_input_buffer(self):
        self._emit('reset')
        return self._inner.reset_input_buffer()

    def __getattr__(self, name):
        return getattr(self._inner, name)


# 6 V 独立供电带载实测（2026-12-17 13:12 / 20:09）：SCS215 比例控制在重力负载下
# J2/J3 存在 11–14 步稳态静差（历史独立钢琴实测容差 18 步）。
# 采用 22 步重力跟随容差与 28 步走廊护栏，保持期仍严格限制相对到位位置漂移 <= 8 步，
# 并保留逐轴软件范围、内部限位、5.5–7.4 V 电压和扭矩全检。
WAYPOINT_TOL = 22
FINAL_TOL = 22
CORRIDOR_TOL = 28
HOLD_DRIFT_TOL = 8
SMOOTH_SPEED = 260
SMOOTH_STEPS_PER_SEC = 160.0
MOTION_MIN_VOLTAGE_V = 5.2


def compute_smooth_duration_ms(before, desired) -> int:
    """沿用钢琴示教的速度参数，按关节步差估算硬件同步插补时长（ms）。"""
    arm_delta = max(abs(a - b) for a, b in zip(before[:5], desired[:5], strict=True))
    jaw_delta = abs(desired[5] - before[5])
    if arm_delta == 0 and jaw_delta > 0:
        return max(240, min(800, round((jaw_delta / 120.0 + 0.16) * 1000)))
    return max(260, min(2200, round((arm_delta / SMOOTH_STEPS_PER_SEC + 0.16) * 1000)))


def send_bus_targets(bus, changed: dict, *, duration_ms: int, speed: int):
    """兼容支持动态 duration_ms/speed 的真机总线与签名简化的测试 FakeBus/Mock。"""
    params = inspect.signature(bus.set_taught_targets).parameters
    if 'duration_ms' in params:
        bus.set_taught_targets(changed, duration_ms=duration_ms, speed=speed)
    else:
        bus.set_taught_targets(changed)


def display_reading(rows):
    positions = tuple(row['position_steps'] for row in rows)
    torques = '/'.join(str(row['torque_register']) for row in rows)
    volts = [row['voltage_v'] for row in rows]
    return ('实测  J1–6   '+'  '.join(map(str,positions)),
            f'电压 {min(volts):.1f}–{max(volts):.1f} V · 扭矩 {torques} · J6 只读')


class EmptyReturn(_Motion):
    def __init__(self, bus, book, cancel, output, *, accept_goal_write_enable=False,
                 smooth=False, min_voltage=None):
        super().__init__(bus, book, cancel, output)
        # The default keeps the original abort protection.  The strict
        # SCSCL-documented path that treats a goal write as an explicit request
        # to enable torque must be requested and is verified with the same
        # goal, position, limit and voltage readbacks before any motion.
        self.accept_goal_write_enable = accept_goal_write_enable
        self.smooth = bool(smooth)
        self.min_voltage = min_voltage
        self.hold_goals = {}
        self.hold_readback = {}
        self.auto_enabled = set()
        self.on_reading = None

    def read(self, *, deadline=None, cleanup=False):
        values = []
        for j in JOINT_IDS:
            if not cleanup:
                check_cancel(self.cancel)
                if deadline is not None and monotonic() > deadline:
                    raise RobotError('stage_timeout', '运动回读超时。')
            row = self.bus.read_joint(j)
            self.last[str(j)] = row
            v = row['voltage_v']
            self.low = v if self.low is None else min(v, self.low)
            self.high = v if self.high is None else max(v, self.high)
            if row['id'] != j or tuple(row['internal_limits_steps']) != self.book.limits[j - 1]:
                raise RobotError('stage_limits', '关节编号或内部限位变化。')
            check_joint(row, self.ranges, expected_torque=int(j in self.enabled), min_voltage=self.min_voltage)
            values.append(row)
        if not cleanup:
            check_cancel(self.cancel)
            if deadline is not None and monotonic() > deadline:
                raise RobotError('stage_timeout', '运动回读超时。')
        if self.on_reading is not None:
            self.on_reading(display_reading(values))
        return tuple(row['position_steps'] for row in values)

    def stationary(self, *, exact=False, cleanup=False, tolerance=None, anchor=None):
        actual = self.read(cleanup=cleanup)
        ref = self.target if anchor is None else anchor
        tol = HOLD_JITTER_TOL if exact else (WAYPOINT_TOL if tolerance is None else tolerance)
        if any(abs(a - b) > tol for a, b in zip(actual, ref, strict=True)):
            raise RobotError('stage_drift', '当前位置偏离已核对的目标，已中止后续动作。')
        return actual

    def reach(self, point, index, *, final=False):
        before = self.target
        desired = point.position
        self.phase = point.name
        self.stationary(tolerance=WAYPOINT_TOL)
        changed = {j: desired[j - 1] for j in JOINT_IDS if before[j - 1] != desired[j - 1]}
        duration_ms = compute_smooth_duration_ms(before, desired) if self.smooth else DURATION_MS
        speed = SMOOTH_SPEED if self.smooth else SPEED
        journal(
            self.output,
            status='pending_target',
            index=index,
            phase=self.phase,
            before=before,
            target=desired,
            duration_ms=duration_ms,
            speed=speed,
        )
        check_cancel(self.cancel)
        start = monotonic()
        deadline = start + duration_ms / 1000 + (2.4 if (final or self.smooth) else 1.8)
        if changed:
            send_bus_targets(self.bus, changed, duration_ms=duration_ms, speed=speed)
            for j, goal in changed.items():
                check_cancel(self.cancel)
                if self.bus.read_goal(j) != goal:
                    raise RobotError('stage_target', '目标寄存器与示教不一致。')
        tol = FINAL_TOL if final else WAYPOINT_TOL
        stable = 0
        observed = before
        while stable < 2:
            observed = self.read(deadline=deadline)
            for j, (a, x, b) in enumerate(zip(before, observed, desired, strict=True), 1):
                if not min(a, b) - CORRIDOR_TOL <= x <= max(a, b) + CORRIDOR_TOL:
                    raise RobotError('stage_corridor', f'J{j} 偏离已核对的起止区间。')
            reached = all(abs(x - b) <= tol for x, b in zip(observed, desired, strict=True))
            stable = stable + 1 if reached and monotonic() >= start + duration_ms / 1000 else 0
            if stable < 2:
                self.cancel.wait(0.08 if self.smooth else 0.05)
        self.target = desired
        journal(
            self.output,
            status='reached',
            index=index,
            phase=self.phase,
            target=desired,
            actual=observed,
            lowest_voltage_v=self.low,
            highest_voltage_v=self.high,
        )

    def start(self):
        self.stationary(exact=True)
        self.phase = 'hold_current'
        for j in ARM:
            check_cancel(self.cancel)
            self.pending_release.add(j)
            self.released = False
            self.last_hold_joint = j
            value = self.target[j-1]
            self.hold_goals[str(j)] = value
            self.bus.set_goal(j,value)
            torque = self.bus.read_torque(j)
            self.hold_torque[str(j)] = torque
            if torque != 0:
                if not (torque == 1 and self.accept_goal_write_enable):
                    raise RobotError('stage_hold', f'J{j} 写保持位置时意外上扭矩，已中止')
                # SCS/SCSCL documentation: writing Goal position automatically
                # sets Torque switch to 1.  A nonzero readback is never treated
                # as success on its own: verify the written goal, the exact
                # position, internal limits and voltage first.
                goal = self.bus.read_goal(j)
                if goal != value:
                    self.hold_readback[str(j)] = dict(goal_written=value, goal_readback=goal)
                    raise RobotError('stage_hold', '保持目标回读不符')
                row = self.bus.read_joint(j)
                self.last[str(j)] = row
                self.hold_readback[str(j)] = {'goal_written': value, 'goal_readback': value,
                                              'joint': row}
                if row['id'] != j or abs(row['position_steps'] - value) > HOLD_JITTER_TOL:
                    raise RobotError('stage_hold', f'J{j} 写保持后位置变化，已中止')
                if tuple(row['internal_limits_steps']) != self.book.limits[j-1]:
                    raise RobotError('stage_hold', f'J{j} 写保持后内部限位变化')
                check_joint(row, self.ranges, expected_torque=1)
                self.enabled.add(j)
                self.auto_enabled.add(j)
                continue
            if self.bus.read_goal(j) != value:
                raise RobotError('stage_hold', '保持目标回读不符')
        self.stationary(exact=True)
        self.phase = 'enable'
        for j in ARM:
            check_cancel(self.cancel)
            if self.bus.read_goal(j) != self.target[j-1]:
                raise RobotError('stage_hold', '使能前目标变化')
            check_cancel(self.cancel)
            if j in self.enabled:
                if self.bus.read_torque(j) != 1:
                    raise RobotError('stage_torque', '未能核对扭矩状态。')
            else:
                # A write failure may occur after the device receives the frame.
                self.released = False
                self.enabled.add(j)
                self.bus.set_torque(j,True)
                if self.bus.read_torque(j) != 1:
                    raise RobotError('stage_torque', '未能核对扭矩状态。')
            self.stationary()
        journal(self.output,status='holding',position=self.target,hold_torque=self.hold_torque,
                accept_goal_write_enable=self.accept_goal_write_enable,
                auto_enabled=sorted(self.auto_enabled))


class HeldFrame:
    """Take a fresh frame between stationary readings. Write only after release."""
    def __init__(self):
        self.last = None
        self.frame = None
        self.seq = None
        self.poses = []

    def observe(self, view, actual):
        if len(self.poses) == 3:
            return
        now = monotonic()
        if self.poses and any(abs(x-y) > HOLD_JITTER_TOL for p in self.poses
                              for x,y in zip(p, actual, strict=True)):
            self.poses.clear()
            self.frame = None
        if len(self.poses) == 1:
            with view.ready:
                if (view.error or view.stop.is_set() or view.frame is None
                        or not self.last < view.stamp <= now or now-view.stamp > .3):
                    self.poses.clear()
                else:
                    self.frame = view.frame.copy()
                    self.seq = view.seq
        self.poses.append(tuple(actual))
        self.last = now

    def save(self, stamp, output, pose):
        if len(self.poses) != 3 or self.frame is None:
            return False
        import cv2
        ok, buf = cv2.imencode('.png', self.frame)
        if not ok:
            return False
        path = LOG / f'{stamp}-calibration.png'
        with path.open('xb') as stream:
            stream.write(buf.tobytes())
        journal(output, status='calibration_frame', target=pose['positions'],
                snapshot_png=path.name, image_sha256=sha256(buf.tobytes()).hexdigest(),
                frame_seq=self.seq, samples=self.poses, actual=self.poses[1])
        return True


def _capture_hold_view(view, stamp, saved_flag):
    """到位保持期间只读采集一帧转正原图并检测九格坐标，绝不抛出中断机械臂释放。"""
    if view is None:
        return None
    try:
        with view.ready:
            if view.error or view.stop.is_set() or view.frame is None or monotonic() - view.stamp > 0.8:
                return {'grid_detected': False, 'reason': view.error or 'camera_stale'}
            frame = view.frame.copy()
            seq = view.seq
    except Exception as exc:
        return {'grid_detected': False, 'reason': f'frame_copy:{type(exc).__name__}'}

    result = {'frame_seq': seq, 'resolution': [int(frame.shape[1]), int(frame.shape[0])]}
    try:
        from .fixed_camera import _board
        marks, grid = _board(frame)
        centers = []
        for r in range(3):
            for c in range(3):
                quad = grid[r:r+2, c:c+2].reshape(4, 2)
                cx, cy = quad.mean(axis=0)
                centers.append([round(float(cx), 1), round(float(cy), 1)])
        result.update(grid_detected=True, marks=list(marks), cell_centers_px=centers)
    except ValueError as err:
        result.update(grid_detected=False, reason=str(err))
    except Exception as exc:
        result.update(grid_detected=False, reason=f'vision:{type(exc).__name__}')

    if (result.get('grid_detected') and not saved_flag[0]) or (not saved_flag[1]):
        try:
            import cv2
            suffix = 'hold-grid.png' if result.get('grid_detected') else 'hold-raw.png'
            png_path = LOG / f'{stamp}-{suffix}'
            ok_enc, buf = cv2.imencode('.png', frame)
            if ok_enc:
                buf.tofile(str(png_path))
                result['snapshot_png'] = png_path.name
                if result.get('grid_detected'):
                    saved_flag[0] = True
                saved_flag[1] = True
        except Exception:
            pass
    return result


def run(bus, route, cancel, output, notify, *, accept_goal_write_enable=False,
        trace=None, wire_trace=None, on_hold=None, smooth=False, min_voltage=None, on_reading=None):
    original_serial = getattr(bus,'_serial',None)
    tracer = None
    if trace is not None and original_serial is not None:
        tracer = _TracingSerial(original_serial,trace)
        bus._serial = tracer
    extra = {'wire_trace': wire_trace} if (wire_trace is not None and tracer is not None) else {}
    target_end = route.steps[-1].position if route.steps else route.start
    motion = EmptyReturn(bus, route, cancel, output,
                         accept_goal_write_enable=accept_goal_write_enable,
                         smooth=smooth, min_voltage=min_voltage)
    motion.on_reading = on_reading
    try:
        try:
            motion.start()
            for i, point in enumerate(route.steps,1):
                notify(f'回位中  {i} / {len(route.steps)}')
                check_cancel(cancel)
                motion.reach(point,i,final=(i==len(route.steps)))
            reached = motion.stationary(tolerance=FINAL_TOL)
            errors = [a - t for a, t in zip(reached, target_end, strict=True)]
            journal(output,status='view_reached',start=route.start,target=target_end,
                    profile=route.profile,actual=reached,error_steps=errors,
                    hold_seconds=HOLD_SECONDS,
                    lowest_voltage_v=motion.low,highest_voltage_v=motion.high,**extra)
            deadline = monotonic()+HOLD_SECONDS
            next_view = 0.0
            while monotonic() < deadline:
                actual_hold = motion.stationary(tolerance=HOLD_DRIFT_TOL, anchor=reached)
                now = monotonic()
                if on_hold is not None and now >= next_view:
                    next_view = now + 1.0
                    info = on_hold(actual_hold)
                    if info:
                        journal(output,status='view_check',actual=actual_hold,
                                lowest_voltage_v=motion.low,**info,**extra)
                notify(f'观察中 · {max(0,ceil(deadline-monotonic()))} 秒后释放，请保持支撑')
                cancel.wait(.1)
        finally:
            if tracer is not None:
                tracer.cleanup = True
            motion.release()
        actual = motion.read(cleanup=True)
        if tracer is not None and tracer.failed:
            raise RobotError('trace_io','释放已核对，但串口记录不完整')
        journal(output,status='released',start=route.start,target=target_end,
                profile=route.profile,after=actual,torque_release_confirmed=motion.released,
                lowest_voltage_v=motion.low,highest_voltage_v=motion.high,**extra)
    except BaseException as error:
        journal(output,status='interrupted',code=getattr(error,'code',type(error).__name__),
                phase=motion.phase,last=motion.last,hold_torque=motion.hold_torque,
                hold_goals=motion.hold_goals,hold_readback=motion.hold_readback,
                auto_enabled=sorted(motion.auto_enabled),
                last_hold_joint=motion.last_hold_joint,
                accept_goal_write_enable=accept_goal_write_enable,
                torque_release_confirmed=motion.released,pending=sorted(motion.pending_release),
                lowest_voltage_v=motion.low,highest_voltage_v=motion.high,**extra)
        raise
    finally:
        if trace is not None and original_serial is not None:
            bus._serial = original_serial


def live(cancel, notify, *, accept_goal_write_enable=False, near_start=False, reference=None,
         allow_supported=False, allow_any_safe=False, smooth=False, view=None, on_bus_open=None,
         expected_target=None, on_reading=None):
    ranges, digest, pose = inputs()
    if expected_target is not None and tuple(pose['positions']) != expected_target:
        raise ValueError('观察位变化，请重开窗口')
    if pose['status'] != 'stable_read_only':
        raise ValueError('缺少三次一致的只读示教记录')
    stamp = datetime.now().strftime('empty-return-%Y%m%d-%H%M%S-%f')
    log_path = LOG/f'{stamp}.jsonl'
    wire_path = LOG/f'{stamp}.wire.jsonl'
    with log_path.open('x',encoding='utf8') as log, wire_path.open('x',encoding='utf8') as trace:
        notify('复核位置、电压、扭矩与限位')
        report = capture(RealRobot('COM3'),ranges,digest)
        journal(log,status='preflight',report=report,wire_trace=wire_path.name,
                accept_goal_write_enable=accept_goal_write_enable)
        if report.get('status') != 'readings_ok':
            raise ValueError(format_preflight_problem(report))
        if (near_start or allow_supported or allow_any_safe) and reference is None:
            raise ValueError('需要现场核对起点')
        route = plan(report,ranges,digest,pose,near_start=near_start,reference=reference,
                     allow_supported=allow_supported,allow_any_safe=allow_any_safe,smooth=smooth)
        journal(log,status='planned',target_sha256=POSE_HASH,profile=route.profile,
                note=route.note,steps=[p.position for p in route.steps],
                smooth=smooth,wire_trace=wire_path.name)
        check_cancel(cancel)
        if on_bus_open is not None:
            on_bus_open()
        saved_flag = [False, False]
        held = HeldFrame()
        def hold_cb(actual):
            held.observe(view, actual)
            return _capture_hold_view(view, stamp, saved_flag)
        with open_bus('COM3') as bus:
            run(bus,route,cancel,log,notify,trace=trace,wire_trace=wire_path.name,
                accept_goal_write_enable=accept_goal_write_enable,on_hold=hold_cb if view is not None else None,
                smooth=smooth,min_voltage=MOTION_MIN_VOLTAGE_V if smooth else None,
                on_reading=on_reading)
        if view is not None:
            return held.save(stamp, log, pose)


def panel(accept_goal_write_enable=False, near_start=False, *, host=None, desk=None,
          allow_supported=False, allow_any_safe=False, smooth=False):
    import tkinter as tk
    from queue import Queue, Empty
    root = tk.Tk() if host is None else host
    if host is None:
        root.title('JARVIS · 观察位回位' if (near_start or allow_supported or allow_any_safe) else 'JARVIS · 空爪回位')
        root.attributes('-topmost',True)
        root.geometry(f'+{max(0,root.winfo_screenwidth()-465)}+60')
    use_watch = near_start or allow_supported or allow_any_safe
    events, cancel = Queue(), Event()
    serial_lock = Lock()
    active = False
    reference = None
    reading = False
    consumed = False
    closed = False
    poll_id = None
    sample_id = None
    observed = Queue()
    panel_target = tuple(inputs()[2]['positions'])
    target_line = '目标  J1–5   ' + '  '.join(map(str, panel_target[:5])) + '  J6只读'
    axes = tk.StringVar(value='当前  只读检查中…')
    meta = tk.StringVar(value='电压/扭矩：等待 COM3 只读采样')
    status = tk.StringVar(value='保持支撑，手离开夹点和运动范围，准备独立断电')
    tk.Label(root,text='回到观察位 · 全程支撑，15 秒后或异常时释放扭矩').pack()
    tk.Label(root,text=target_line,font=('Consolas',10)).pack()
    if use_watch:
        tk.Label(root,textvariable=axes,font=('Consolas',10)).pack()
        tk.Label(root,textvariable=meta,font=('Consolas',9)).pack()
    if accept_goal_write_enable:
        tk.Label(root,text='本轮按 SCS/SCSCL 文档接受写目标自动使能；仍核对目标、位置、限位、电压与释放',
                 wraplength=390).pack()
    else:
        tk.Label(root,text='当前为默认严格模式（写保持后若扭矩为 1 将立即中止并释放，保存原始帧）',
                 wraplength=390).pack()
    tk.Label(root,textvariable=status,wraplength=390,height=3,justify='left').pack()

    def worker(ref_snapshot):
        touched_bus = False
        def mark_bus():
            nonlocal touched_bus
            touched_bus = True
        try:
            with serial_lock:
                saved = live(cancel,lambda text:events.put((False,text,False)),
                     accept_goal_write_enable=accept_goal_write_enable,
                     near_start=near_start,reference=ref_snapshot,
                     allow_supported=allow_supported,
                     allow_any_safe=allow_any_safe,
                     smooth=smooth,
                     view=desk.view if desk else None,
                     on_bus_open=mark_bus, expected_target=panel_target,
                     on_reading=lambda pair: events.put((None,pair,False)))
            msg = '回位结束，已核对释放（扭矩为 0）'
            if saved is not None:
                msg += '。已保存固定画面，请关闭并打开 P1 点「棋子重标」' if saved else '。未取得稳定标定帧'
        except Exception as e:
            msg = str(e) if isinstance(e,(RobotError,ValueError)) else f'通信或记录失败（{type(e).__name__}），请检查断电与支撑'
            if cancel.is_set() and getattr(e,'code','')=='stopped':
                msg = '已停止并核对释放，请保持支撑' if touched_bus else '已取消，未发送动作指令'
        events.put((True,msg,touched_bus))

    def watch():
        if not serial_lock.acquire(blocking=False):
            observed.put((None,None,None,None))
            return
        try:
            ranges,digest,pose=inputs()
            if tuple(pose['positions']) != panel_target:
                raise ValueError('观察位变化，请重开窗口')
            report=capture(RealRobot('COM3'),ranges,digest)
            if report.get('status')!='readings_ok':
                rows=(report.get('snapshot') or {}).get('joints') or []
                point=tuple(j['position_steps'] for j in rows) if len(rows)==6 else None
                v_txt=(f'电压 {report.get("voltage_min_v")}–{report.get("voltage_max_v")} V · 扭矩 '
                       + '/'.join(str(j.get('torque_register','?')) for j in rows)) if rows else 'COM3 无有效舵机回读'
                observed.put((point,None,format_preflight_problem(report),v_txt))
                return
            rows=report['snapshot']['joints']
            point=tuple(j['position_steps'] for j in rows)
            v_txt=(f'电压 {report["voltage_min_v"]:.1f}–{report["voltage_max_v"]:.1f} V · 扭矩 '
                   + '/'.join(str(j['torque_register']) for j in rows) + ' · J6 只读')
            profile,problems,_=diagnose_start(point,ranges,tuple(pose['positions']),
                                              allow_supported=allow_supported,
                                              allow_any_safe=allow_any_safe)
            if profile is None:
                observed.put((point,None,'未就绪 · '+'；'.join(problems),v_txt))
                return
            try:
                route=plan(report,ranges,digest,pose,near_start=near_start,
                           allow_supported=allow_supported,allow_any_safe=allow_any_safe,
                           smooth=smooth)
            except ValueError as e:
                observed.put((point,None,str(e),v_txt))
                return
            observed.put((point,route,f'就绪（{route.note}，共 {len(route.steps)} 段），确认支撑、清场和独立断电',v_txt))
        except Exception as exc:
            observed.put((None,None,f'只读检查异常（{type(exc).__name__}：{exc}）','COM3 只读异常'))
        finally:
            serial_lock.release()

    def schedule_sample(delay=1200):
        nonlocal sample_id
        if closed or not use_watch:
            return
        if sample_id is not None:
            try:
                root.after_cancel(sample_id)
            except Exception:
                pass
        sample_id = root.after(delay, sample)

    def sample():
        nonlocal reading, sample_id
        sample_id = None
        if closed or active or consumed or reading:
            return
        reading=True
        Thread(target=watch,daemon=True).start()

    def reset_for_recheck():
        nonlocal consumed, reference
        if active or closed:
            return
        cancel.clear()
        consumed = False
        reference = None
        go.config(text='支撑就绪，开始回位', command=start, state='disabled' if use_watch else 'normal')
        halt.config(text='停止并释放  Esc')
        status.set('正在重新只读核对六轴状态（不运动）…')
        if use_watch:
            sample()

    def start():
        nonlocal active,consumed
        if active or consumed or closed:
            return
        if use_watch and reading:
            status.set('正在完成本轮只读读取，请 1 秒后再点')
            return
        if use_watch and reference is None:
            status.set('尚未核对稳定起点，请等待当前读数就绪')
            return
        if desk and (desk.busy or (desk.view and (desk.view.error or monotonic()-desk.view.stamp>1))):
            status.set('请等相机恢复且当前任务结束')
            return
        cancel.clear()
        consumed=True
        active = True
        axes.set('实测  等待运动回读…')
        meta.set('正在复核起点')
        if desk:
            desk.busy=True
            desk.cancel=cancel
            desk.refresh()
        go.config(state='disabled')
        Thread(target=worker,args=(reference,),daemon=False).start()

    def stop(*_):
        if active:
            cancel.set()
            status.set('停止中，请保持支撑。紧急情况请独立断电')
        elif host is None:
            cleanup()
            root.destroy()
        else:
            desk.close()

    def cleanup():
        nonlocal closed, poll_id, sample_id
        closed = True
        if active:
            cancel.set()
        for tid in (poll_id, sample_id):
            if tid is not None:
                try:
                    root.after_cancel(tid)
                except Exception:
                    pass
        poll_id = sample_id = None

    def poll():
        nonlocal active,reading,reference,consumed,poll_id
        if closed and not active:
            return
        if use_watch and reading:
            try:
                point,route,message,v_txt=observed.get_nowait()
                reading=False
                if message is not None:
                    stable=bool(route and reference and max(abs(x-y) for x,y in zip(reference,point)) <= 3)
                    reference=point if route else None
                    axes.set('起点  J1–6   '+'  '.join(map(str,point)) if point else '起点  无有效读数')
                    meta.set(v_txt or '')
                    if not active and not consumed:
                        status.set(message if not route or stable else '等待支撑稳定（连续两次读数差 ≤ 3 步）')
                        go.config(state='normal' if stable else 'disabled')
                if not active and not consumed and not closed:
                    schedule_sample(1200)
            except Empty:
                pass
        try:
            while True:
                finished,text,touched_bus = events.get_nowait()
                if finished is None:
                    axes.set(text[0])
                    meta.set(text[1])
                    continue
                if finished:
                    active = False
                    axes.set('本轮已结束，实时回读已停止')
                    meta.set('')
                    if desk:
                        desk.busy=False
                        desk.refresh()
                        if desk.closing:
                            cleanup()
                            if '独立断电' in text or '释放未确认' in text:
                                from tkinter.messagebox import showerror
                                showerror('检查机械臂', text, parent=desk.root)
                            desk.root.destroy()
                            return
                    if not touched_bus:
                        # 尚未向舵机写任何帧即被预检/规划拒绝：解除锁死，允许调整后重试
                        consumed = False
                        reference = None
                        cancel.clear()
                        go.config(text='支撑就绪，开始回位', command=start,
                                  state='disabled' if use_watch else 'normal')
                        if use_watch and not closed:
                            schedule_sample(800)
                    else:
                        # 已触及总线：不自动重试，允许用户手动触发重新只读核对
                        go.config(text='重新只读核对（不运动）', command=reset_for_recheck, state='normal')
                        halt.config(text='关闭')
                if finished or not cancel.is_set():
                    status.set(text)
        except Empty:
            pass
        if not closed or active:
            poll_id = root.after(50,poll)

    go = tk.Button(root,text='支撑就绪，开始回位',command=start,bg='#1953AE',fg='white',height=2)
    go.pack(fill='x',padx=10)
    halt = tk.Button(root,text='停止并释放  Esc',command=stop,bg='#a32227',fg='white',height=2)
    halt.pack(fill='x',padx=10,pady=8)
    if host is None:
        root.bind('<Escape>',stop)
        root.protocol('WM_DELETE_WINDOW',stop)
    else:
        desk.observe_stop = stop
        desk.observe_cleanup = cleanup
        desk.root.bind('<Escape>',lambda event: stop() if active else desk.stop())
    if use_watch:
        go.config(state='disabled')
        sample()
    poll()
    if host is None:
        root.mainloop()


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--confirm',action='store_true')
    parser.add_argument('--near-start',action='store_true',help='只读显示近距离起点，启动时复核')
    parser.add_argument('--supported-start',action='store_true',help='允许从已核对的常用支撑走廊平滑过渡回观察位')
    parser.add_argument('--report',type=Path,help='离线预览指定体检 JSON（仅用于 --dry-run）')
    parser.add_argument('--accept-goal-write-enable',action='store_true',
                        help='按飞特 SCS/SCSCL 文档接受写目标自动使能；仅用于已核对证据的空爪回位，默认仍严格中止')
    args=parser.parse_args()
    current = inputs()
    sample_path = args.report or (NEAR_START if args.near_start else START)
    route=plan(read_config(sample_path)[0],*current,near_start=args.near_start,
               allow_supported=args.supported_start)
    end_pos = route.steps[-1].position if route.steps else route.start
    print('offline',route.start,'->',end_pos,len(route.steps),route.profile,
          'goal-write-enable' if args.accept_goal_write_enable else 'strict-hold')
    if args.confirm:
        panel(accept_goal_write_enable=args.accept_goal_write_enable,
              near_start=args.near_start,allow_supported=args.supported_start)


if __name__=='__main__':
    main()
