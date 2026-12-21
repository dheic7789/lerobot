"""Operator-only taught cycles. No network, model, camera or playback code."""

from time import monotonic

from ..arm_route import fresh, journal
from ..commission import DURATION_MS, SPEED, check_joint, open_bus, release_checked
from ..preflight import JOINT_IDS
from ..robot import RobotError, check_cancel
from .recipe import SETTLE, beat_seconds, unit


def _positions(rows):
    return tuple(row["position_steps"] for row in rows)


class _Motion:
    """One short session, starting from a supported, torque-off park position."""

    def __init__(self, bus, book, cancel, output):
        self.bus = bus
        self.book = book
        self.cancel = cancel
        self.output = output
        self.enabled = set()
        self.pending_release = set()
        self.hold_torque = {}
        self.last_hold_joint = None
        self.ranges = dict(zip(JOINT_IDS, book.ranges, strict=True))
        self.target = book.at("park")
        self.low = self.high = None
        self.last = {}
        self.released = None
        self.phase = "initial"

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
            check_joint(row, self.ranges, expected_torque=int(j in self.enabled))
            values.append(row)
        if not cleanup:
            check_cancel(self.cancel)
            if deadline is not None and monotonic() > deadline:
                raise RobotError("stage_timeout", "运动回读超时。")
        return _positions(values)

    def stationary(self, *, exact=False, cleanup=False):
        actual = self.read(cleanup=cleanup)
        tolerance = 0 if exact else SETTLE
        if any(abs(a - b) > tolerance for a, b in zip(actual, self.target, strict=True)):
            raise RobotError("stage_drift", "当前位置偏离已核对的目标，已中止后续动作。")
        return actual

    def start(self):
        self.stationary(exact=True)
        self.phase = "hold_current"
        for j, value in enumerate(self.target, 1):
            check_cancel(self.cancel)
            # An interrupted goal write can take effect before acknowledgment.
            self.released = False
            self.pending_release.add(j)
            self.last_hold_joint = j
            self.bus.set_goal(j, value)
            torque = self.bus.read_torque(j)
            self.hold_torque[str(j)] = torque
            if torque != 0:
                raise RobotError("stage_hold", f"J{j} 写入保持位置后扭矩开启，已中止后续写入。")
            if self.bus.read_goal(j) != value:
                raise RobotError("stage_hold", "保持目标写入后未得到确认。")
        self.stationary(exact=True)
        self.phase = "enable"
        for j in JOINT_IDS:
            check_cancel(self.cancel)
            if self.bus.read_goal(j) != self.target[j - 1]:
                raise RobotError("stage_hold", "使能前保持目标不一致。")
            check_cancel(self.cancel)
            # A write failure may occur after the device receives the frame.
            self.released = False
            self.enabled.add(j)
            self.bus.set_torque(j, True)
            if self.bus.read_torque(j) != 1:
                raise RobotError("stage_torque", "未能核对扭矩状态。")
            self.stationary(exact=True)
        journal(self.output, status="holding", position=self.target, lowest_voltage_v=self.low)

    def reach(self, point, index):
        before = self.target
        desired = point.position
        self.phase = point.name
        self.stationary()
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
        deadline = start + DURATION_MS / 1000 + 1.6
        self.bus.set_taught_targets(changed)
        for j, goal in changed.items():
            check_cancel(self.cancel)
            if self.bus.read_goal(j) != goal:
                raise RobotError("stage_target", "目标寄存器与示教不一致。")
        stable = 0
        while stable < 2:
            observed = self.read(deadline=deadline)
            for j, (a, x, b) in enumerate(zip(before, observed, desired, strict=True), 1):
                if not min(a, b) - SETTLE <= x <= max(a, b) + SETTLE:
                    raise RobotError("stage_corridor", f"J{j} 偏离已核对的起止区间。")
            reached = all(abs(x - b) <= SETTLE for x, b in zip(observed, desired, strict=True))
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

    def run(self, segment):
        self.start()
        index = 0
        # Mechanical limits take precedence over requested musical tempo. Never
        # shorten a movement to chase a missed beat or skip a release.
        seconds = beat_seconds(segment.bpm)
        for cycle in segment.units:
            started = monotonic()
            for point in cycle.points:
                index += 1
                self.reach(point, index)
            self.stationary()
            journal(
                self.output,
                status="cycle_returned",
                unit=cycle.name,
                beats=cycle.beats,
                acoustic_verification=False,
                object_verification=False,
            )
            if seconds:
                remain = started + cycle.beats * seconds - monotonic()
                while remain > 0:
                    self.cancel.wait(min(remain, 0.12))
                    self.stationary()
                    remain = started + cycle.beats * seconds - monotonic()

    def release(self):
        if not self.pending_release:
            return
        # Continue attempting release on other axes even if any single reply is lost.
        for j in sorted(self.pending_release, reverse=True):
            try:
                release_checked(self.bus, j, enable_attempted=j in self.enabled)
                self.pending_release.remove(j)
                self.enabled.discard(j)
            except (Exception, KeyboardInterrupt):
                continue
        self.released = not self.pending_release
        if not self.released:
            raise RobotError("stage_release", "扭矩释放未确认，请保持支撑并立即使用独立断电装置。")


def execute_segment(book, segment, report, cancel, output, *, confirm):
    """Rebuild all points from the verified book. No supplied array is trusted as a goal."""
    book.live_match(report)
    if not 1 <= len(segment.units) <= 42:
        raise ValueError("任务段长度无效。")
    for cycle in segment.units:
        if (
            unit(book, cycle.name, cycle.beats) != cycle
            or cycle.piano != bool(segment.bpm)
            or type(cycle.beats) not in (int, float)
            or cycle.beats not in (0.5, 1, 1.5, 2)
        ):
            raise ValueError("任务段与示教不一致。")
    if type(segment.bpm) is not int or (
        not 60 <= segment.bpm <= 140 if segment.bpm else len(segment.units) != 1
    ):
        raise ValueError("任务段的节拍或取放次数无效。")
    motion = None
    meta = {
        "port": book.port,
        "teaching_sha256": book.identity,
        "segment_sha256": segment.identity,
        "units": [u.name for u in segment.units],
    }
    journal(output, status="awaiting_operator", **meta)
    try:
        check_cancel(cancel)
        fresh(report)
        phrase = f"MOVE {book.port} {segment.identity[:8]}"
        if confirm(phrase, cancel) is not True:
            raise RobotError("declined", "本段没有得到明确批准。")
        fresh(report)
        check_cancel(cancel)
        with open_bus(book.port) as bus:
            motion = _Motion(bus, book, cancel, output)
            try:
                motion.run(segment)
            finally:
                motion.release()
            # Do not advance on an unverified return or a post-release shift.
            actual = motion.stationary(cleanup=True, exact=True)
        check_cancel(cancel)
        result = {
            **meta,
            "position_after_release": actual,
            "torque_release_confirmed": motion.released,
            "lowest_voltage_v": motion.low,
            "highest_voltage_v": motion.high,
        }
        journal(output, status="returned_and_released", **result)
        return result
    except BaseException as error:
        journal(
            output,
            status="failed",
            **meta,
            code=getattr(error, "code", type(error).__name__),
            phase=motion.phase if motion else "before_enable",
            hold_torque=motion.hold_torque if motion else {},
            last_hold_joint=motion.last_hold_joint if motion else None,
            unconfirmed_joints=sorted(motion.pending_release) if motion else [],
            torque_release_confirmed=motion.released if motion else None,
            lowest_voltage_v=motion.low if motion else None,
            highest_voltage_v=motion.high if motion else None,
            last_readings=motion.last if motion else {},
        )
        raise
