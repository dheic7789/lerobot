"""Commissioning regression tests. Every serial object is in memory."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hal_helpers import TempDir, fake_serial_module
from jarvis_app.commission import CommissionBus, execute_jog, load_preflight_report, main, make_plan, run_confirmed
from jarvis_app.preflight import JOINT_IDS, capture, load_ranges
from jarvis_app.robot import RobotError


RANGES = {joint: (400, 600) for joint in JOINT_IDS}
DIGEST = "a" * 64


def snapshot(digest=DIGEST):
    return {
        "mode": "real_read_only", "status": "readings_ok", "port": "COM99",
        "motion_enabled": False, "issues": [],
        "software_ranges_sha256": digest, "software_ranges_checked": True,
        "software_ranges_steps": {str(j): list(bounds) for j, bounds in RANGES.items()},
        "snapshot": {"mode": "real_read_only", "joints": [
            {"id": joint, "position_steps": 500, "voltage_v": 6.0, "torque_register": 0,
             "internal_limits_steps": [350, 650]}
            for joint in JOINT_IDS
        ]},
    }


def frame(joint, instruction, payload):
    body = bytes((joint, len(payload) + 2, instruction, *payload))
    return b"\xff\xff" + body + bytes(((~sum(body)) & 255,))


class FakeServoSerial:
    """Records frames and updates only the addressed fake motor register."""

    def __init__(self):
        self.serial = fake_serial_module().Serial("COM99", 1000000)
        self.position = {joint: 500 for joint in JOINT_IDS}
        self.torque = dict.fromkeys(JOINT_IDS, 0)
        self.voltage = dict.fromkeys(JOINT_IDS, 60)
        self.goal = dict(self.position)
        self.limits = dict.fromkeys(JOINT_IDS, (350, 650))
        self.follow = True
        self.on_hold = None
        self.on_enable = None
        self.on_delta = None
        self.on_release = None
        self.lose_reply = None
        self.reject_release = False
        self.ignore_goal = False
        self.bus = CommissionBus(self, SimpleNamespace(arm_lib=SimpleNamespace(make_frame=frame),
                                                       _read_register=self.read_register))

    @property
    def writes(self):
        return self.serial.writes

    def read_register(self, serial_port, joint, register, length):
        if self.lose_reply == (joint, register):
            return None
        values = {0x38: self.position[joint], 0x3E: self.voltage[joint], 0x28: self.torque[joint],
                  0x09: (self.limits[joint][0] << 16) | self.limits[joint][1], 0x2A: self.goal[joint]}
        return values[register].to_bytes(length, "big")

    def reset_input_buffer(self):
        self.serial.reset_input_buffer()

    def read(self, size):
        return self.serial.read(size)

    def write(self, payload):
        size = self.serial.write(payload)
        joint, register = payload[2], payload[5]
        if register == 0x28:
            if payload[6] or not self.reject_release:
                self.torque[joint] = payload[6]
                callback = self.on_enable if payload[6] else self.on_release
                if callback:
                    callback()
        elif register == 0x2A:
            target = int.from_bytes(payload[6:8], "big")
            if not self.ignore_goal:
                self.goal[joint] = target
            if self.torque[joint]:
                if self.follow:
                    self.position[joint] = target
                if self.on_delta:
                    self.on_delta()
            elif self.on_hold:
                self.on_hold()
        return size


class CommissionTest(unittest.TestCase):
    def setUp(self):
        self.plan = make_plan(snapshot(), RANGES, DIGEST, joint=2, delta=5)
        self.device = FakeServoSerial()
        self.cancel = Event()

    def run_jog(self):
        return execute_jog(self.device.bus, self.plan, self.cancel)

    def assert_code(self, code):
        with self.assertRaises(RobotError) as failure:
            self.run_jog()
        self.assertEqual(failure.exception.code, code)

    def test_signed_steps_and_preflight_fingerprint(self):
        plan = make_plan(snapshot(), RANGES, DIGEST, joint=1, delta=-3)
        self.assertEqual((plan.start, plan.target), (500, 497))
        with self.assertRaises(ValueError):
            make_plan(snapshot(), RANGES, "b" * 64, joint=1, delta=3)
        for joint, delta in ((6, 1), (3, 6), (3, 0), (True, 1), (1, False)):
            with self.subTest(joint=joint, delta=delta), self.assertRaises(ValueError):
                make_plan(snapshot(), RANGES, DIGEST, joint, delta)

    def test_plan_rejects_limit_violation_and_invalid_telemetry(self):
        report = snapshot()
        report["snapshot"]["joints"][1]["position_steps"] = 598
        with self.assertRaisesRegex(RobotError, "软件范围"):
            make_plan(report, RANGES, DIGEST, joint=2, delta=5)
        report["snapshot"]["joints"][1]["internal_limits_steps"] = ["350", 650]
        with self.assertRaisesRegex(ValueError, "格式"):
            make_plan(report, RANGES, DIGEST, joint=2, delta=5)

    def test_plan_rejects_missing_or_conflicting_report_evidence(self):
        reports = [
            {**snapshot(), "motion_enabled": True},
            {**snapshot(), "issues": [{"joint_id": 2, "code": "voltage_outside_window"}]},
            {**snapshot(), "software_ranges_steps": None},
            {**snapshot(), "software_ranges_steps": {**snapshot()["software_ranges_steps"], "2": [410, 600]}},
            {**snapshot(), "snapshot": {**snapshot()["snapshot"], "mode": "mock"}},
            {k: v for k, v in snapshot().items() if k != "motion_enabled"},
            {k: v for k, v in snapshot().items() if k != "software_ranges_steps"},
        ]
        duplicated = snapshot()
        duplicated["snapshot"]["joints"][1]["id"] = 1
        reports.append(duplicated)
        for report in reports:
            with self.subTest(report=report), self.assertRaises(ValueError):
                make_plan(report, RANGES, DIGEST, joint=2, delta=5)

    def test_plan_accepts_valid_capture_in_memory_and_after_loading_json(self):
        backend = SimpleNamespace(mode="real_read_only", port="COM99", state=lambda: snapshot()["snapshot"])
        report = capture(backend, RANGES, DIGEST)
        with TempDir() as tmp:
            path = tmp / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8-sig")
            for candidate in (report, load_preflight_report(path)):
                self.assertEqual(make_plan(candidate, RANGES, DIGEST, joint=2, delta=5), self.plan)

    def test_report_loader_rejects_duplicate_json_fields_and_oversized_reports(self):
        with TempDir() as tmp:
            path = tmp / "report.json"
            path.write_text('{"snapshot":{"mode":"mock","mode":"real_read_only"}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复"):
                load_preflight_report(path)
            path.write_bytes(b" " * 65537)
            with self.assertRaisesRegex(ValueError, "64 KiB"):
                load_preflight_report(path)

    def test_exact_unicast_frames_and_verified_release(self):
        result = self.run_jog()
        self.assertEqual(self.device.writes, [
            bytes.fromhex("ff ff 02 09 03 2a 01 f4 02 58 00 dc 9c"),
            bytes.fromhex("ff ff 02 04 03 28 01 cd"),
            bytes.fromhex("ff ff 02 09 03 2a 01 f9 02 58 00 dc 97"),
            bytes.fromhex("ff ff 02 04 03 28 00 ce"),
        ])
        self.assertEqual(result["position_before_release_steps"], 505)
        self.assertEqual(result["position_after_release_steps"], 505)
        self.assertTrue(result["torque_released"])
        self.assertEqual(set(self.device.torque.values()), {0})

    def test_prechecks_are_write_free(self):
        for attribute, value, code in (
            ("voltage", 49, "commission_precheck"),
            ("torque", 1, "commission_precheck"),
            ("limits", (410, 650), "commission_precheck"),
            ("position", 501, "commission_stale"),
        ):
            with self.subTest(attribute=attribute):
                self.device = FakeServoSerial()
                getattr(self.device, attribute)[5] = value
                self.assert_code(code)
                self.assertEqual(self.device.writes, [])
        self.device = FakeServoSerial()
        self.device.lose_reply = (3, 0x38)
        self.assert_code("telemetry_missing")
        self.assertEqual(self.device.writes, [])

    def test_unverified_hold_goal_cannot_turn_torque_on(self):
        self.device.goal[2] = 400
        self.device.ignore_goal = True
        self.assert_code("commission_goal")
        self.assertEqual([packet[5] for packet in self.device.writes], [0x2A])

    def test_live_limits_must_match_report_even_if_software_limits_still_fit(self):
        self.device.limits[5] = (360, 640)
        self.assert_code("commission_stale")
        self.assertEqual(self.device.writes, [])

    def test_non_target_position_changed_after_hold_blocks_enable(self):
        self.device.on_hold = lambda: self.device.position.__setitem__(5, 501)
        self.assert_code("commission_stale")
        self.assertEqual([packet[5] for packet in self.device.writes], [0x2A])
        self.assertEqual(self.device.torque[2], 0)

    def test_non_target_voltage_drop_after_enable_blocks_target_write(self):
        self.device.on_enable = lambda: self.device.voltage.__setitem__(5, 49)
        self.assert_code("commission_precheck")
        self.assertEqual([packet[5] for packet in self.device.writes], [0x2A, 0x28, 0x28])
        self.assertEqual(self.device.torque[2], 0)

    def test_other_joint_fault_during_motion_releases_only_target_joint(self):
        for attribute, value, code in (
            ("position", 501, "commission_stale"),
            ("voltage", 49, "commission_precheck"),
            ("torque", 1, "commission_precheck"),
            ("limits", (360, 640), "commission_stale"),
        ):
            with self.subTest(attribute=attribute):
                self.device = FakeServoSerial()
                self.device.on_delta = lambda: getattr(self.device, attribute).__setitem__(5, value)
                self.assert_code(code)
                self.assertEqual([packet[2] for packet in self.device.writes], [2] * 4)
                self.assertEqual(self.device.torque[2], 0)
                self.assertEqual(self.device.torque[5], 1 if attribute == "torque" else 0)

    def test_sample_returning_past_deadline_cannot_count_as_reached(self):
        clock = SimpleNamespace(now=0)
        reads_at_target = []
        read_joint = self.device.bus.read_joint

        def read_with_delayed_second_sample(joint):
            state = read_joint(joint)
            if joint == 2 and state["position_steps"] == 505:
                reads_at_target.append(state)
                if len(reads_at_target) == 2:
                    clock.now = 2
            return state

        with (
            patch("jarvis_app.commission.monotonic", side_effect=lambda: clock.now),
            patch.object(self.device.bus, "read_joint", side_effect=read_with_delayed_second_sample),
        ):
            self.assert_code("commission_timeout")
        self.assertEqual(len(reads_at_target), 2)
        self.assertEqual(self.device.position[2], 505)
        self.assertEqual(self.device.torque[2], 0)

    def test_post_release_position_is_separate_from_reached_position(self):
        self.device.on_release = lambda: self.device.position.__setitem__(2, 504)
        result = self.run_jog()
        self.assertEqual(result["position_before_release_steps"], 505)
        self.assertEqual(result["position_after_release_steps"], 504)
        self.assertTrue(result["torque_released"])

    def test_post_release_fault_prevents_success(self):
        self.device.on_release = lambda: self.device.position.__setitem__(2, 521)
        self.assert_code("commission_postcheck")
        self.assertEqual(self.device.torque[2], 0)

    def test_cli_saves_success_and_failure_receipts_without_overwriting(self):
        with TempDir() as tmp:
            ranges = tmp / "ranges.json"
            ranges.write_text(json.dumps({str(j): {"min_step": low, "max_step": high}
                                          for j, (low, high) in RANGES.items()}), encoding="utf-8")
            report = tmp / "report.json"
            report.write_text(json.dumps(snapshot(load_ranges(ranges)[1])), encoding="utf-8")
            flags = ["execute", "--ranges-file", str(ranges), "--preflight-report", str(report),
                     "--joint", "2", "--delta-steps", "5"]
            success = tmp / "success.json"
            failed = tmp / "failed.json"
            with (
                patch("jarvis_app.commission.open_bus") as opened,
                patch("jarvis_app.commission.sys.stdin.isatty", return_value=True),
                patch("builtins.input", return_value="NO") as confirmation,
                redirect_stdout(StringIO()), redirect_stderr(StringIO()),
            ):
                opened.return_value = nullcontext(self.device.bus)
                self.assertEqual(main([*flags, "--result", str(success)]), 2)
                self.assertFalse(success.exists())
                opened.assert_not_called()
                confirmation.return_value = self.plan.confirmation
                self.assertEqual(main([*flags, "--result", str(success)]), 0)
                passed = json.loads(success.read_text(encoding="utf-8"))
                self.assertEqual(passed["status"], "completed")
                self.assertEqual(passed["position_after_release_steps"], 505)
                self.assertEqual(main([*flags, "--result", str(success)]), 2)
                self.assertEqual(opened.call_count, 1)
                self.assertEqual(json.loads(success.read_text(encoding="utf-8")), passed)
                self.device = FakeServoSerial()
                self.device.reject_release = True
                opened.return_value = nullcontext(self.device.bus)
                self.assertEqual(main([*flags, "--result", str(failed)]), 2)
                rejected = json.loads(failed.read_text(encoding="utf-8"))
                self.assertEqual(rejected["status"], "failed")
                self.assertEqual(rejected["error"]["code"], "commission_release")
                self.assertFalse(rejected["torque_release_confirmed"])

    def test_loss_of_voltage_under_load_releases_only_owned_motor(self):
        self.device.on_delta = lambda: self.device.voltage.__setitem__(2, 49)
        self.assert_code("commission_precheck")
        self.assertEqual(self.device.writes[-1], bytes.fromhex("ff ff 02 04 03 28 00 ce"))
        self.assertEqual(set(self.device.torque.values()), {0})

    def test_cancel_after_target_write_releases_owned_motor(self):
        self.device.on_delta = self.cancel.set
        self.assert_code("stopped")
        self.assertEqual(set(self.device.torque.values()), {0})
        self.assertEqual(len(self.device.writes), 4)

    def test_terminal_interrupt_during_goal_or_feedback_verifies_release_in_receipt(self):
        for phase in ("goal", "feedback"):
            with self.subTest(phase=phase), TempDir() as tmp:
                self.device = FakeServoSerial()
                report = tmp / "interrupted.json"
                read_joint = self.device.bus.read_joint

                def interrupt_goal():
                    raise KeyboardInterrupt

                def read_until_moving(joint):
                    if phase == "feedback" and self.device.position[2] == 505:
                        raise KeyboardInterrupt
                    return read_joint(joint)

                if phase == "goal":
                    self.device.on_delta = interrupt_goal
                with (
                    patch("jarvis_app.commission.open_bus", return_value=nullcontext(self.device.bus)),
                    patch.object(self.device.bus, "read_joint", side_effect=read_until_moving),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    run_confirmed(self.plan, report.open("x", encoding="utf-8"))
                result = json.loads(report.read_text(encoding="utf-8"))
                self.assertEqual(result["error"]["code"], "stopped")
                self.assertTrue(result["torque_release_confirmed"])
                self.assertEqual(self.device.torque[2], 0)
                self.assertEqual([packet[2] for packet in self.device.writes], [2] * 4)

    def test_terminal_interrupt_during_release_reports_unconfirmed(self):
        def interrupt_release():
            raise KeyboardInterrupt

        self.device.on_release = interrupt_release
        with TempDir() as tmp:
            report = tmp / "interrupted.json"
            with (
                patch("jarvis_app.commission.open_bus", return_value=nullcontext(self.device.bus)),
                self.assertRaises(RobotError) as caught,
            ):
                run_confirmed(self.plan, report.open("x", encoding="utf-8"))
            self.assertEqual(caught.exception.code, "commission_release")
            result = json.loads(report.read_text(encoding="utf-8"))
            self.assertFalse(result["torque_release_confirmed"])
            self.assertEqual(result["error"]["code"], "commission_release")

    def test_no_motion_times_out_and_releases(self):
        self.device.follow = False
        with patch("jarvis_app.commission.monotonic", side_effect=[0, 2]):
            self.assert_code("commission_timeout")
        self.assertEqual(self.device.torque[2], 0)

    def test_failed_release_cannot_report_success(self):
        self.device.reject_release = True
        self.assert_code("commission_release")

    def test_disconnected_after_goal_attempts_release_without_retrying_motion(self):
        offline = Event()
        self.device.on_delta = offline.set
        original_read = self.device.bus._legacy._read_register
        original_write = self.device.write

        def read(*args):
            if offline.is_set():
                raise OSError("fake port disconnected")
            return original_read(*args)

        def write(packet):
            if offline.is_set():
                raise OSError("fake port disconnected")
            return original_write(packet)

        with (
            patch.object(self.device.bus._legacy, "_read_register", side_effect=read),
            patch.object(self.device, "write", side_effect=write) as writes,
        ):
            self.assert_code("commission_release")
        self.assertEqual([call.args[0][5] for call in writes.call_args_list], [0x2A, 0x28, 0x2A, 0x28])
        self.assertEqual(writes.call_args.args[0], bytes.fromhex("ff ff 02 04 03 28 00 ce"))
        self.assertEqual(len(self.device.writes), 3)

    def test_deviation_from_authorized_interval_releases(self):
        self.device.on_delta = lambda: self.device.position.__setitem__(2, 520)
        self.assert_code("commission_deviation")
        self.assertEqual(self.device.torque[2], 0)
        self.assertEqual(len(self.device.writes), 4)

    def test_cli_opens_bus_only_after_matching_interactive_confirmation(self):
        with TempDir() as tmp:
            ranges = tmp / "ranges.json"
            ranges.write_text(json.dumps({j: {"min_step": low, "max_step": high}
                                          for j, (low, high) in RANGES.items()}), encoding="utf-8")
            report = tmp / "report.json"
            report.write_text(json.dumps(snapshot(load_ranges(ranges)[1])), encoding="utf-8")
            flags = ["--ranges-file", str(ranges), "--preflight-report", str(report),
                     "--joint", "2", "--delta-steps", "5"]
            with (
                patch("jarvis_app.commission.open_bus") as opened,
                patch("jarvis_app.commission.sys.stdin.isatty", return_value=True) as tty,
                patch("builtins.input", return_value="NO") as confirmation,
                redirect_stdout(StringIO()), redirect_stderr(StringIO()),
            ):
                self.assertEqual(main(["plan", *flags]), 0)
                self.assertEqual(main(["execute", *flags]), 2)
                tty.return_value = False
                confirmation.reset_mock()
                self.assertEqual(main(["execute", *flags]), 2)
                confirmation.assert_not_called()
                opened.assert_not_called()
                tty.return_value = True
                confirmation.return_value = self.plan.confirmation
                opened.return_value = nullcontext(self.device.bus)
                self.assertEqual(main(["execute", *flags]), 0)
                opened.assert_called_once_with("COM99")
                self.assertEqual(self.device.position[2], 505)
                self.assertEqual(self.device.torque[2], 0)


if __name__ == "__main__":
    unittest.main()
