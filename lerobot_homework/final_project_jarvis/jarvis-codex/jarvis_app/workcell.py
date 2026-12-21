"""One explicitly selected workcell. Never open a port merely to enter a session."""
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

from .arm_route import Inspection, fresh
from .arm_trials import combine_trials, verify_trial
from .arm_session import Dialogue
from .commission import checked_snapshot, load_preflight_report
from .motion_plan import POSE_LABELS, parse_profile
from .preflight import capture, load_ranges, save_report
from .record_poses import build
from .robot import RealRobot, RobotError, check_cancel


class Workcell:
    """Operator actions are separate from natural-language tasks.

    The application must be started explicitly in hardware mode. A model has no
    access to the methods here, or to the independent confirmation channel.
    """

    def __init__(self, provider, port, ranges_file, records, *, profile=None, trial=None):
        self.reader = RealRobot(port)   # validates the explicit COM name, no connection
        self.provider = provider
        self.ranges_file = Path(ranges_file)
        self.ranges, self.digest = load_ranges(self.ranges_file)
        self.records = Path(records)
        self.records.mkdir(exist_ok=True, parents=True)
        self.profile = load_preflight_report(profile) if profile else None
        if profile:
            if parse_profile(self.profile).synthetic:
                raise ValueError("现场会话不能导入合成工位。")
        self.trial = load_preflight_report(trial) if trial else None
        if trial and not isinstance(self.trial, dict):
            raise ValueError("点动验收文件格式无效。")
        self.dialogue = None
        self.last_report = None
        self.receipt = None
        self.taught = {}
        self.last_file = None
        self._locked = False

    @property
    def port(self):
        return self.reader.port

    @property
    def ready(self):
        return (self.dialogue is not None and not self.dialogue.needs_read
                and self.last_report is not None and not self.stopped)

    @property
    def stopped(self):
        return self._locked or bool(self.dialogue and self.dialogue.stopped)

    def stop(self):
        self._locked = True
        self.last_report = None
        self.receipt = None
        if self.dialogue:
            self.dialogue.stop()

    def reset(self):
        if self.dialogue:
            self.dialogue.reset()
            self.dialogue.invalidate_read()
        self._locked = False
        self.last_report = None

    def _path(self, kind, suffix=".json"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        return self.records / f"{stamp}-{kind}-{uuid4().hex[:8]}{suffix}"

    def _check_ranges(self):
        ranges, digest = load_ranges(self.ranges_file)
        if ranges != self.ranges or digest != self.digest:
            raise ValueError("软件范围文件已改变，请重新核对装配并启动新会话。")

    def _require_read(self):
        if self.stopped:
            raise ValueError("软件停止已锁定，请先核对支撑和扭矩状态，再手动解除并重新体检。")
        if not self.ready:
            raise ValueError("请先进行新的只读体检。")
        fresh(self.last_report)
        self._check_ranges()

    def read(self, cancel=None):
        """The only operator command which starts a read-only preflight."""
        cancel = cancel if cancel is not None else Event()
        if self.dialogue:
            self.dialogue.invalidate_read()
        self.last_report = None
        self.last_file = None
        self._check_ranges()
        check_cancel(cancel)
        report = capture(self.reader, self.ranges, self.digest)
        path = self._path("read")
        save_report(path, report)
        self.last_file = path
        check_cancel(cancel)
        if report["status"] != "readings_ok":
            self.receipt = None
            if report.get("error"):
                error = report["error"]
                raise RobotError(error["code"], error["message"])
            reason = "，".join(f"J{r['joint_id']} {r['code']}" for r in report["issues"])
            raise RobotError("preflight", "体检未通过：" + reason)
        inspection = Inspection.check(report, self.ranges, self.digest, self.trial, self.profile)
        if self.dialogue is None:
            self.dialogue = Dialogue(self.provider, inspection=inspection)
        else:
            self.dialogue.refresh(inspection)
        if self.stopped:
            self.dialogue.stop()
        else:
            self.last_report = report
        return report

    def teach(self, name):
        """Record the latest already-read position, without touching the serial bus."""
        self._require_read()
        self.dialogue.discard()
        if name not in POSE_LABELS:
            raise ValueError("可记录原位、左侧、右侧或准备位。")
        if self.profile is not None and not self.taught:
            raise ValueError("已加载工位表。重新示教请在新会话中开始，原工位不会被覆盖。")
        if not self.taught and name != "home":
            raise ValueError("第一次记录请先指定原位。")
        if name in self.taught:
            raise ValueError("此名称已记录，不能覆盖。")
        snapshots = {**self.taught, name:self.last_report}
        if len(snapshots) == 1:
            self.taught = snapshots
            return None
        profile = build(snapshots, self.ranges, self.digest)
        inspection = Inspection.check(self.last_report, self.ranges, self.digest, self.trial, profile)
        path = self._path("poses")
        save_report(path, profile)
        self.dialogue.refresh(inspection)
        self.profile = profile
        self.taught = snapshots
        self.last_file = path
        return path

    def accept_trial(self, joint):
        """Record a human acceptance only after an independent exact six-axis recheck."""
        self._require_read()
        self.dialogue.discard()
        if not self.receipt:
            raise ValueError("没有可验收的单步记录，请先完成一次单关节一步点动并再次体检。")
        record, plan = self.receipt
        if type(joint) is not int or joint != plan.joint:
            raise ValueError("验收关节与上次点动不一致。")
        port, position, limits = checked_snapshot(self.last_report, self.ranges, self.digest)
        if port != plan.port or position != plan.after or limits != plan.internal_limits:
            self.receipt = None
            raise ValueError("复检与点动结果不匹配，本次无法验收。")
        verify_trial(record, plan)
        trial = combine_trials(self.trial,record)
        inspection = Inspection.check(self.last_report,self.ranges,self.digest,trial,self.profile)
        path = self._path("accepted")
        save_report(path,trial)
        self.dialogue.refresh(inspection)
        self.last_file = path
        self.trial = trial
        self.receipt = None
        return path

    def execute(self, proposal, cancel, *, confirm, notify):
        """Consume one exact proposal. Re-reading is necessary after any attempt."""
        self._require_read()
        if proposal is None or self.dialogue.pending is not proposal:
            raise ValueError("请先提交自然语言请求并核对最新预览。")
        self.last_report = None
        self.receipt = None
        path = self._path("motion", ".jsonl")
        self.last_file = None

        def local_confirm(phrase, cancel):
            if confirm(phrase, cancel) is not True:
                return False
            check_cancel(cancel)
            self._check_ranges()
            return True

        try:
            with path.open("x", encoding="utf-8") as output:
                self.last_file = path
                receipts = self.dialogue.run_supervised(
                    proposal, cancel, output, confirm=local_confirm, notify=notify)
            check_cancel(cancel)
        except BaseException:
            self.stop()
            raise
        if len(receipts) == 1:
            plan = proposal.steps[0][1]
            if abs(plan.target - plan.start) == 1:
                self.receipt = ({**receipts[0], "status":"completed",
                                 "time_utc":datetime.now(timezone.utc).isoformat()}, plan)
        return path
