"""Offline integration checks. Reuse the course serial fake, never open a device."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from .arm_route import main
from .preflight import load_ranges
from .record_poses import main as record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
try:
    from test_commission import FakeServoSerial, TempDir, snapshot, frame
finally:
    sys.path.pop(0)


class WireStatusTest(unittest.TestCase):
    def bus(self, *responses):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .commission import CommissionBus
        port = Mock()
        port.write.side_effect = len
        port.read.side_effect = [bytes.fromhex(x) for x in responses]
        return CommissionBus(port, SimpleNamespace(arm_lib=SimpleNamespace(make_frame=frame)))

    def test_recorded_position_and_release_frames(self):
        from .commission import release_checked, check_joint
        for position, expected in [("ffff04040102b044", 688), ("ffff040401028c68", 652)]:
            bus = self.bus(position, frame(4, 1, [55]).hex(), "ffff04030100f7",
                           frame(4, 0, [0, 0, 3, 255]).hex())
            row = bus.read_joint(4)
            self.assertEqual((row["position_steps"], row["voltage_v"], row["torque_register"]),
                             (expected, 5.5, 0))
            self.assertTrue(row["voltage_warning"])
            check_joint(row, {4: (219, 846)}, min_voltage=5.2)
        for j, ack, rx in [(6, "ffff060201f6", "ffff06030100f5"),
                           (5, "ffff050201f7", "ffff05030100f6"),
                           (4, "ffff040201f8", "ffff04030100f7"),
                           (6, "ffff060200f7", "ffff06030000f6")]:
            bus = self.bus(ack, rx)
            release_checked(bus, j, enable_attempted=True)
            self.assertEqual(bus.voltage_warning_frames.get(j, 0), 2 * int(rx[8:10], 16))
            self.assertEqual(bus._serial.write.call_args.args[0], frame(j, 2, [0x28, 1]))

    def test_reject_other_status_bits_and_invalid_frames(self):
        from .robot import RobotError
        for status in range(2, 256):
            with self.assertRaises(RobotError) as ctx:
                self.bus(frame(4, status, [0]).hex()).read_torque(4)
            self.assertEqual(ctx.exception.code, "servo_status")
        for rx in ["ffff04030100f6", "ffff04030100", "feff04030100f7",
                   "ffff05030100f6", "ffff04040100f6", "ffff04030100f700"]:
            with self.assertRaises(RobotError) as ctx:
                self.bus(rx).read_torque(4)
            self.assertEqual(ctx.exception.code, "telemetry_missing")

    def test_optional_write_reply_is_checked_when_present(self):
        from .robot import RobotError
        from .commission import release_checked
        release_checked(self.bus("", "ffff04030100f7"), 4, enable_attempted=True)
        for ack in ("ffff040201f9", frame(4, 0x21, []).hex()):
            with self.assertRaises(RobotError):
                self.bus(ack).set_torque(4, True)

    def test_read_only_preflight_preserves_warning_and_rejects_low_voltage(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .preflight import capture
        from .robot import RealRobot
        replies = []
        for j in range(1, 7):
            for payload in ([1, 244], [50 if j == 4 else 60], [0], [0, 0, 3, 255]):
                replies.append(frame(j, int(j == 4), payload))
        port = Mock()
        port.write.side_effect = len
        port.read.side_effect = replies
        serial = SimpleNamespace(Serial=lambda *a, **kw: nullcontext(port))
        common = SimpleNamespace(arm_lib=SimpleNamespace(make_frame=frame, BAUDRATE=1000000))
        driver = RealRobot("COM99")
        with patch.object(driver, "_dependencies", return_value=(serial, common)):
            report = capture(driver, {j: (400, 600) for j in range(1, 7)})
        self.assertEqual(report["status"], "needs_attention")
        self.assertEqual(report["voltage_min_v"], 5.0)
        self.assertEqual(report["snapshot"]["voltage_warning_frames"], {4: 4})
        self.assertEqual([call.args[0][4] for call in port.write.call_args_list], [2] * 24)

    def test_warning_with_torque_on_fails_and_other_axes_still_release(self):
        from .commission import release_checked
        from .robot import RobotError
        from .stage.supervised import _Motion
        from types import SimpleNamespace
        stuck = ("ffff050201f7", "ffff05030101f5")
        with self.assertRaises(RobotError) as ctx:
            release_checked(self.bus(*stuck), 5, enable_attempted=True)
        self.assertEqual(ctx.exception.code, "commission_release")
        motion = SimpleNamespace(bus=self.bus(*stuck, "ffff040201f8", "ffff04030100f7"),
                                 pending_release={4, 5}, enabled={4, 5})
        with self.assertRaises(RobotError) as ctx:
            _Motion.release(motion)
        self.assertEqual(ctx.exception.code, "stage_release")
        self.assertEqual(motion.pending_release, {5})


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TempDir())
        self.device = FakeServoSerial()
        self.opened = self.enterContext(patch("jarvis_app.arm_route.open_bus",
                                              side_effect=lambda _: nullcontext(self.device.bus)))
        self.enterContext(patch("jarvis_app.arm_route.sys.stdin.isatty", return_value=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        ranges = {str(i): {"min_step": 400, "max_step": 600} for i in range(1, 7)}
        self.save("ranges", ranges)
        digest = load_ranges(self.folder / "ranges")[1]
        self.report = snapshot(digest)
        self.report["time_utc"] = datetime.now(timezone.utc).isoformat()
        self.save("report", self.report)
        for name, pos in (("left",501), ("right",499)):
            other = snapshot(digest)
            other["snapshot"]["joints"][0]["position_steps"] = pos
            self.save(name, other)
        self.assertEqual(record(["--home",str(self.folder/"report"),"--left",str(self.folder/"left"),
                                 "--right",str(self.folder/"right"),"--ranges-file",str(self.folder/"ranges"),
                                 "--output",str(self.folder/"profile")]), 0)
        self.profile = json.loads((self.folder/"profile").read_text(encoding="utf-8"))
        self.trial = dict(status="completed", port="COM99", software_ranges_sha256=digest,
                          torque_release_confirmed=True, torque_released=True, joint=1,
                          start_steps=500, target_steps=501, position_before_release_steps=501,
                          position_after_release_steps=501, lowest_voltage_v=6.0)
        self.save("trial", self.trial)
        self.files = ["--profile", str(self.folder/"profile"), "--ranges-file", str(self.folder/"ranges"),
                      "--preflight-report", str(self.folder/"report")]
        self.confirm = ["--confirm","--port","COM99","--result",str(self.folder/"receipt")]
        self.prompt = self.enterContext(patch("builtins.input", return_value="1 left MOVE COM99 J1 500->501"))

    def save(self, name, content):
        (self.folder/name).write_text(json.dumps(content), encoding="utf-8")

    def invoke(self, text="去左边", trial=False, extra=()):
        args = ["--text", text, *self.files, *self.confirm, *extra]
        if trial:
            args.extend(["--trial", str(self.folder/"trial")])
        return main(args)

    def records(self):
        return [json.loads(line) for line in (self.folder/"receipt").read_text(encoding="utf-8").splitlines()]

    def test_default_offline(self):
        self.assertEqual(main(["--text","去左侧",*self.files]), 0)
        self.assertEqual(main(["--text","先去左侧，再去右边","--dry-run"]), 0)
        self.opened.assert_not_called()

    def remote(self, arguments):
        call = {"type":"function", "id":"proposal",
                "function":{"name":"preview_route", "arguments":arguments}}
        response = {"choices":[{"message":{"tool_calls":[call]}}]}
        self.enterContext(patch("jarvis_app.agent.os")).environ = {"DEEPSEEK_API_KEY":"offline"}
        opener = self.enterContext(patch("jarvis_app.agent.urllib.request.build_opener")).return_value
        opener.open.return_value = BytesIO(json.dumps(response).encode())
        return opener

    def test_language_to_wire(self):
        opener = self.remote('{"poses":["left"]}')
        self.assertEqual(self.invoke("麻烦把机械臂挪到左手边吧", extra=["--deepseek"]), 0)
        self.assertEqual(self.device.position[1], 501)
        self.assertFalse(any(self.device.torque.values()))
        payload = opener.open.call_args.args[0].data
        self.assertNotIn(b"COM99", payload)
        self.assertNotIn(b"500", payload)
        self.assertEqual(len(self.device.writes), 4)

    def test_duplicate_model_fields(self):
        self.remote('{"poses":["right"],"poses":["left"]}')
        self.assertEqual(self.invoke("麻烦往左挪一下", extra=["--deepseek"]), 2)
        self.opened.assert_not_called()

    def test_model_wrong_direction(self):
        self.remote('{"poses":["right"]}')
        self.assertEqual(self.invoke("麻烦往左挪一下", extra=["--deepseek"]), 2)
        self.prompt.assert_not_called()
        self.opened.assert_not_called()

    def test_post_release_drift(self):
        self.device.on_release = lambda: self.device.position.update({1:500})
        self.assertEqual(self.invoke("去左侧，回原位", True), 2)
        self.assertEqual(self.records()[-1]["code"], "route_drift")
        self.assertEqual(self.opened.call_count, 1)

    def test_no_terminal(self):
        with patch("jarvis_app.arm_route.sys.stdin.isatty",return_value=False):
            self.assertEqual(self.invoke(), 2)
        self.opened.assert_not_called()

    def test_duplicate_range_fields(self):
        file = self.folder/"ranges"
        file.write_text('{"1":{},' + file.read_text(encoding="utf-8")[1:], encoding="utf-8")
        with self.assertRaises(ValueError):
            load_ranges(file)

    def test_binding(self):
        self.profile["workcell"]["internal_limits"][2][0] += 1
        self.save("profile", self.profile)
        self.assertEqual(self.invoke(), 2)
        self.opened.assert_not_called()

    def test_trial_mismatch(self):
        self.trial["joint"] = 2
        self.save("trial", self.trial)
        self.assertEqual(self.invoke("去左边，再回原位", True), 2)
        self.opened.assert_not_called()

    def test_single(self):
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.device.position[1], 501)
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(self.records()[-1]["status"], "completed")
        self.assertEqual(self.invoke(), 2)
        self.assertEqual(self.opened.call_count, 1)

    def test_route(self):
        self.prompt.side_effect = ["1 left MOVE COM99 J1 500->501","2 right MOVE COM99 J1 501->499",
                                   "3 home MOVE COM99 J1 499->500"]
        self.assertEqual(self.invoke("先去左边，然后去右边，最后回原位", True), 0)
        self.assertEqual([r["position_after_release_steps"] for r in self.records()
                          if r["status"]=="completed"], [501,499,500])
        self.assertFalse(any(self.device.torque.values()))

    def test_invalid_tail(self):
        for pose in ([490]+[500]*5, [501,501,501,500,500,500], [501]+[500]*4+[501]):
            self.profile["poses"]["right"] = pose
            self.save("profile", self.profile)
            self.assertEqual(self.invoke("去左侧，再去右侧", True), 2)
        self.opened.assert_not_called()

    def test_authorization(self):
        self.assertEqual(self.invoke("去左边，再回原位"), 2)
        self.assertEqual(self.invoke("不要去左侧"), 2)
        self.assertEqual(self.invoke(extra=["--port","COM98"]), 2)
        self.prompt.return_value = "yes"
        self.assertEqual(self.invoke(), 2)
        self.opened.assert_not_called()

    def test_synthetic(self):
        self.profile["source"] = "synthetic"
        self.save("profile", self.profile)
        self.assertEqual(self.invoke(), 2)
        self.opened.assert_not_called()

    def test_stale(self):
        self.report["time_utc"] = "2020-01-01T00:00:00+00:00"
        self.save("report", self.report)
        self.assertEqual(self.invoke(), 2)
        self.opened.assert_not_called()

    def test_start_moved(self):
        self.device.position[3] += 1
        self.assertEqual(self.invoke(), 2)
        self.assertFalse(self.device.writes)

    def noisy_reads(self, joint, changes):
        read = self.device.bus.read_joint
        pending = iter(changes)
        def sample(jid):
            state = read(jid)
            if jid == joint:
                state.update(next(pending, {}))
            return state
        self.device.bus.read_joint = sample

    def test_isolated_idle_glitch_requires_two_exact_returns(self):
        self.noisy_reads(6,[dict(position_steps=499),{},{}])
        self.assertEqual(self.invoke(),0)
        self.assertEqual(self.records()[-1]["idle_rechecks"][0]["steps"],[499,500,500])

    def test_second_recheck_changed(self):
        self.noisy_reads(6,[dict(position_steps=499),{},dict(position_steps=499)])
        self.assertEqual(self.invoke(),2)
        self.assertFalse(self.device.writes)

    def test_recheck_voltage_fault(self):
        self.noisy_reads(6,[dict(position_steps=499),dict(voltage_v=4.8)])
        self.assertEqual(self.invoke(),2)
        self.assertFalse(self.device.writes)
        self.assertEqual(self.records()[-1]["code"],"commission_precheck")

    def test_no_filter_for_target_or_larger_change(self):
        self.noisy_reads(1,[dict(position_steps=501)])
        self.assertEqual(self.invoke(),2)
        self.assertFalse(self.device.writes)

    def test_no_filter_for_two_steps(self):
        self.noisy_reads(6,[dict(position_steps=498)])
        self.assertEqual(self.invoke(),2)
        self.assertFalse(self.device.writes)

    def test_no_filter_under_torque(self):
        self.noisy_reads(6,[{},{},dict(position_steps=499)])
        self.assertEqual(self.invoke(),2)
        self.assertEqual(self.device.torque[1],0)
        self.assertNotIn("idle_rechecks",self.records()[-1])

    def test_hold_activates_torque_abort_and_release(self):
        self.device.on_hold = lambda: self.device.torque.update({1:1})
        self.assertEqual(self.invoke(),2)
        self.assertEqual(self.device.torque[1],0)
        self.assertEqual([p[5] for p in self.device.writes],[0x2a,0x28])
        self.assertEqual(self.device.writes[-1][6],0)
        result = self.records()[-1]
        self.assertEqual(result["phase"],"hold")
        self.assertEqual(result["code"],"commission_precheck")
        self.assertTrue(result["torque_release_confirmed"])

    def test_replay_496_to_497_using_course_frame_encoder(self):
        """Reconstruct the hold, not a capture of the incident's wire traffic."""
        from types import SimpleNamespace
        from .robot import RealRobot
        course = Path(__file__).resolve().parents[2] / "期末作业-弹钢琴"
        if not (course / "common.py").is_file():
            self.skipTest("需要本地课程协议编码器")
        with patch.dict(sys.modules,{"serial":SimpleNamespace()}), patch.object(sys,"path",list(sys.path)):
            sys.modules.pop("arm",None)
            _,legacy = RealRobot("COM99",driver_dir=course)._dependencies()
        self.device.bus._legacy = SimpleNamespace(arm_lib=legacy.arm_lib,
                                                 _read_register=self.device.read_register)
        self.device.position[1] = self.device.goal[1] = 496
        self.report["snapshot"]["joints"][0]["position_steps"] = 496
        self.save("report",self.report)
        self.device.on_hold = lambda: self.device.torque.update({1:1})
        self.prompt.return_value = "1 jog MOVE COM99 J1 496->497"
        self.assertEqual(main(["--text","底座正向一步",*self.files[2:],*self.confirm]),2)
        self.assertEqual(self.device.writes,[
            bytes.fromhex("ff ff 01 09 03 2a 01 f0 02 58 00 dc a1"),
            bytes.fromhex("ff ff 01 04 03 28 00 cf"),
        ])
        result = self.records()[-1]
        self.assertEqual(result["hold_position_steps"],496)
        self.assertEqual(result["before_hold"]["torque_register"],0)
        self.assertEqual(result["before_hold"]["position_steps"],496)
        self.assertEqual(result["hold_torque_register"],1)
        self.assertTrue(result["torque_release_confirmed"])
        self.assertIn("未发送 497",result["notice"])

    def test_hold_write_fails_after_activation(self):
        def partial_write():
            self.device.torque[1] = 1
            raise OSError()
        self.device.on_hold = partial_write
        self.assertEqual(self.invoke(),2)
        self.assertEqual(self.device.torque[1],0)
        self.assertTrue(self.records()[-1]["torque_release_confirmed"])

    def test_hold_release_fault_cannot_hide(self):
        self.device.on_hold = lambda: self.device.torque.update({1:1})
        self.device.reject_release = True
        self.assertEqual(self.invoke(),2)
        result = self.records()[-1]
        self.assertEqual(result["code"],"commission_release")
        self.assertIs(result["torque_release_confirmed"],False)

    def test_late_enable_on_second_cleanup_sample(self):
        def partial_write():
            raise OSError("lost hold acknowledgement")
        self.device.on_hold = partial_write
        original = self.device.bus.read_torque
        def late(joint):
            state = original(joint)
            if len(self.device.writes)==1 and joint==1:
                self.device.torque[1] = 1
            return state
        self.device.bus.read_torque = late
        self.assertEqual(self.invoke(),2)
        self.assertEqual(self.device.torque[1],0)
        self.assertTrue(self.records()[-1]["torque_release_confirmed"])
        self.assertEqual(self.device.writes[-1][5:7],bytes([0x28,0]))

    def test_drop(self):
        self.device.on_enable = lambda: self.device.voltage.update({3: 48})
        self.assertEqual(self.invoke("去左侧，回原位", True), 2)
        self.assertEqual(self.device.position[1], 500)
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(self.opened.call_count, 1)
        self.assertTrue(self.records()[-1]["torque_release_confirmed"])
        self.assertEqual(self.records()[-1]["lowest_voltage_v"], 4.8)
        self.assertEqual(self.records()[-1]["last_readings"]["3"]["voltage_v"], 4.8)

    def test_cancel(self):
        def interrupt():
            raise KeyboardInterrupt
        self.device.on_delta = interrupt
        self.assertEqual(self.invoke("去左侧，回原位", True), 130)
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(self.opened.call_count, 1)

    def test_release_failed(self):
        self.device.reject_release = True
        self.assertEqual(self.invoke("去左侧，回原位", True), 2)
        self.assertEqual(self.records()[-1]["code"], "commission_release")
        self.assertEqual(self.opened.call_count, 1)


if __name__ == "__main__":
    unittest.main()
