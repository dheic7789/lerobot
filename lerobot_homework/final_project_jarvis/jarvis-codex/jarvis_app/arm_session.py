"""Stateful planning shared by the operator console and the offline desktop.

All serial access stays in the explicit supervised executor. An inspection can
be consumed by one attempt only. Updating any input invalidates a pending plan.
"""
from dataclasses import dataclass, replace
from threading import Event, Lock
from time import monotonic

from .arm_language import interpret
from .deepseek_arm import DeepSeekArm
from .arm_types import Context, Intent, Travel
from .arm_route import Inspection, fresh, simulate_jog, supervise
from .commission import JogPlan
from .motion_plan import MotionPlan, POSE_LABELS, plan_route, sample_profile, simulate
from .robot import RobotError, check_cancel


def _arm_id(inspection):
    rows = inspection.report["snapshot"]["joints"]
    return (inspection.port, inspection.digest,
            tuple(sorted((row["id"],tuple(row["internal_limits_steps"])) for row in rows)))


@dataclass(frozen=True)
class Proposal:
    intent: Intent
    start: tuple[int, ...]
    targets: tuple[tuple[str, tuple[int, ...]], ...]
    simulation: MotionPlan | None
    steps: tuple[tuple[str, JogPlan], ...]

    @property
    def end(self):
        return self.targets[-1][1]

    def rows(self):
        before = self.start
        for index, (name, target) in enumerate(self.targets, 1):
            changes = "  ".join(f"J{j} {a} → {b} ({b-a:+d})"
                                for j, (a,b) in enumerate(zip(before, target, strict=True), 1) if a != b)
            yield index, POSE_LABELS.get(name, "点动"), changes
            before = target

    def summary(self):
        return "\n".join(f"{i}. {name}   {changes}" for i,name,changes in self.rows())


def make_proposal(context, intent, inspection=None):
    if intent.kind not in ("motion", "preview"):
        raise ValueError("没有可预演的动作。")
    start = context.position
    profile = context.profile
    if intent.route:
        # Visiting the current station is already satisfied. Never invent a move.
        route = []
        previous = start
        for name in intent.route:
            if not profile or name not in profile.poses:
                raise ValueError("路线包含没有定义的工位。")
            target = profile.poses[name]
            if previous != target:
                route.append(name)
                previous = target
        if not route:
            raise ValueError("当前位置已满足请求。")
        if len(route) != len(intent.route):
            intent = replace(intent, route=tuple(route), reason=intent.reason + "已略过当前位置。")
    if inspection is not None:
        if inspection.position != start or profile != inspection.profile:
            raise ValueError("体检与当前会话不一致。")
        steps = inspection.compile(intent)
        return Proposal(intent, start, tuple((name, step.after) for name,step in steps), None, steps)
    if not profile:
        raise ValueError("模拟需要工位表。")
    if intent.jog:
        target = simulate_jog(start, profile.limits, intent.jog)
        simulation = MotionPlan(profile.synthetic, start, (("jog", target),), (target,))
    else:
        simulation = plan_route(profile, start, intent.route)
    return Proposal(intent, start, simulation.waypoints, simulation, ())


class Dialogue:
    """A single-user session. New text only proposes a task; it never executes one."""

    def __init__(self, provider, *, profile=None, inspection=None):
        if inspection is not None and profile is not None:
            raise ValueError("不能混用预演和实机工位。")
        self.provider = provider
        self._inspection = inspection
        self._hardware = inspection is not None
        self._arm_id = _arm_id(inspection) if inspection is not None else None
        self._lock = Lock()
        self._active = None
        self._question_expires = 0
        self._stopped = False
        self._pending = None
        if inspection is not None:
            self._context = inspection.context()
        else:
            profile = profile or sample_profile()
            self._context = Context(profile.poses[profile.origin], profile)

    @property
    def context(self):
        return self._context

    @property
    def hardware(self):
        return self._hardware

    @property
    def needs_read(self):
        return self.hardware and self._inspection is None

    @property
    def pending(self):
        return self._pending

    @property
    def stopped(self):
        return self._stopped

    def _idle(self):
        if self._active is not None:
            raise RobotError("busy", "正在处理上一项任务。")

    def stop(self):
        with self._lock:
            self._stopped = True
            self._context = replace(self.context, question=None)
            self._pending = None
            if self._active is not None:
                self._active.set()
            if self.hardware:
                self._inspection = None

    def reset(self):
        with self._lock:
            self._idle()
            self._pending = None
            self._stopped = False

    def discard(self):
        with self._lock:
            self._idle()
            self._pending = None
            self._context = replace(self.context, question=None)

    def invalidate_read(self):
        """Call before attempting a fresh inspection, even if that inspection fails."""
        with self._lock:
            self._idle()
            self._pending = None
            self._inspection = None
            self._context = replace(self._context, colors=(), question=None)

    def set_colors(self, colors):
        with self._lock:
            self._idle()
            self._pending = None
            self._context = replace(self._context, colors=(), question=None)
            if len(colors) > 12 or any(c not in ("红","绿","蓝") for c in colors):
                raise ValueError("仅支持最多 12 个红绿蓝球。")
            self._context = replace(self._context, colors=tuple(colors))

    def ask(self, text, cancel=None):
        cancel = cancel if cancel is not None else Event()
        with self._lock:
            self._idle()
            previous = self._pending
            self._pending = None
            if self.needs_read:
                raise ValueError("上次体检已失效，请先重新只读检查。")
            self._active = cancel
            context = replace(self.context, pending=previous.intent if previous else None,
                              question=self.context.question if monotonic() < self._question_expires else None)
            self._context = replace(self.context, question=None)
            inspection = self._inspection
        try:
            if isinstance(self.provider, DeepSeekArm):
                intent = self.provider.plan(text, context, cancel)
            else:
                intent = interpret(self.provider, text, context, cancel)
            check_cancel(cancel)
            if intent.kind == "stop":
                self.stop()
                return intent, None
            if intent.kind in ("clarify","learn","forget"):
                with self._lock:
                    check_cancel(cancel)
                    if self.stopped:
                        raise RobotError("stopped","已停止，请先解除锁定。")
                    if intent.kind == "clarify":
                        self._context = replace(self.context,question=intent.question)
                        self._question_expires = monotonic()+60
                    else:
                        routines = self.context.routines
                        if intent.kind == "learn":
                            routines = routines + (intent.routine,)
                        else:
                            routines = tuple(item for item in routines if item != intent.routine)
                        self._context = replace(self.context,routines=routines)
                return intent, None
            if intent.kind == "state" and inspection:
                voltages = [row["voltage_v"] for row in inspection.report["snapshot"]["joints"]]
                intent = replace(intent, reason=intent.reason +
                                 f" 体检电压 {min(voltages):.1f}–{max(voltages):.1f} V。")
            if intent.kind not in ("motion", "preview"):
                return intent, None
            if inspection:
                fresh(inspection.report)
            proposal = make_proposal(context, intent, inspection)
            with self._lock:
                check_cancel(cancel)
                if self.stopped:
                    raise RobotError("stopped", "已锁定新动作。请手动解除停止。")
                if intent.kind == "motion":
                    self._pending = proposal
                return proposal.intent, proposal
        finally:
            with self._lock:
                self._active = None

    def _take(self, proposal, cancel, *, hardware):
        with self._lock:
            self._idle()
            if self.hardware != hardware or self.stopped:
                raise ValueError("运行模式不一致或软件停止已锁定。")
            if proposal is None or self.pending is not proposal or proposal.start != self.context.position:
                raise ValueError("方案已失效，请按当前位置重新规划。")
            self._pending = None
            check_cancel(cancel)
            inspection = self._inspection
            if hardware:
                self._inspection = None
                if inspection is None:
                    raise ValueError("必须重新体检。")
                fresh(inspection.report)
                if inspection.compile(proposal.intent) != proposal.steps:
                    raise ValueError("目标与预览不符，拒绝执行。")
            self._active = cancel
            return inspection

    def _finish(self, proposal, position, success):
        with self._lock:
            if success and self._active.is_set():
                success = False
            last = Travel(proposal.intent, proposal.start, position) if success else None
            self._context = replace(self.context, position=position, last=last)
            self._active = None
            if not success:
                self._stopped = True

    def run_simulation(self, proposal, cancel, on_frame, *, simulator=simulate):
        self._take(proposal, cancel, hardware=False)
        position = proposal.start
        def update(target):
            nonlocal position
            position = target
            on_frame(target)
        success = False
        try:
            simulator(proposal.simulation, cancel, update)
            success = position == proposal.end
            if not success:
                raise ValueError("模拟未到达最后一个工位。")
        finally:
            self._finish(proposal, position, success)
        check_cancel(cancel)
        return position

    def run_supervised(self, proposal, cancel, output, *, confirm, notify):
        inspection = self._take(proposal, cancel, hardware=True)
        position = proposal.start
        success = False
        try:
            receipts = supervise(proposal.steps, inspection.report, output, cancel, confirm=confirm, notify=notify)
            check_cancel(cancel)
            if len(receipts) != len(proposal.steps):
                raise ValueError("动作回读不完整，必须重新体检。")
            for receipt, (_, step) in zip(receipts, proposal.steps, strict=True):
                positions = tuple(receipt["last_readings"][str(i)]["position_steps"] for i in range(1,7))
                if receipt["torque_release_confirmed"] is not True or positions != step.after:
                    raise ValueError("释放后实际位置与目标不一致，必须重新体检。")
                position = positions
            success = position == proposal.end
            if not success:
                raise ValueError("未确认最后一个目标位置。")
        finally:
            self._finish(proposal, position, success)
        check_cancel(cancel)
        return receipts

    def refresh(self, inspection: Inspection):
        """Only carry memory across a fresh read when geometry and observed end still match."""
        with self._lock:
            self._idle()
            if not self.hardware:
                raise ValueError("模拟会话不能切换到真机。")
            self._pending = None
            self._inspection = None
            fresh(inspection.report)
            if _arm_id(inspection) != self._arm_id:
                raise ValueError("端口、范围或内部限位变化，请重新核对当前装配并开始新会话。")
            old = self.context
            last = old.last if old.position == inspection.position and old.profile == inspection.profile else None
            routines = old.routines if old.profile == inspection.profile else ()
            self._context = replace(inspection.context(), last=last, routines=routines)
            self._inspection = inspection
