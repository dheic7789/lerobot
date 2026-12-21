"""Independent wire checks and fault injection. Every port open is replaced."""

import json
import unittest
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from ..check_arm_route import FakeServoSerial
from ..robot import Cancelled, RobotError
from .check_recipe import PARK, book, report, show
from .recipe import Segment, compile_plan, unit
from .supervised import execute_segment


class FakeStageSerial(FakeServoSerial):
    def __init__(self):
        super().__init__()
        self.sync = []
        self.partial = False

    def write(self, payload):
        if payload[2] != 0xFE:
            return super().write(payload)
        if (
            payload[:2] != b"\xff\xff"
            or payload[3] != len(payload) - 4
            or payload[4:7] != b"\x83\x2a\x06"
            or (len(payload) - 8) % 7
            or sum(payload[2:]) & 255 != 255
        ):
            raise AssertionError("invalid synchronized wire packet")
        size = self.serial.write(payload)
        data = {}
        for offset in range(7, len(payload) - 1, 7):
            j = payload[offset]
            if not 1 <= j <= 5 or j in data or not self.torque[j]:
                raise AssertionError("invalid motor in group")
            if payload[offset + 3 : offset + 7] != bytes([2, 88, 0, 220]):
                raise AssertionError("duration/speed")
            value = int.from_bytes(payload[offset + 1 : offset + 3], "big")
            data[j] = value
            if not self.ignore_goal:
                self.goal[j] = value
                if self.follow:
                    self.position[j] = value
        self.sync.append(data)
        if self.on_delta:
            self.on_delta()
        return size - 1 if self.partial else size


class Instant(Event):
    def __init__(self):
        super().__init__()
        self.clock = 100.0

    def wait(self, timeout=None):
        self.clock += timeout or 0.01
        return self.is_set()


class Driver(unittest.TestCase):
    def setUp(self):
        self.device = FakeStageSerial()
        self.opener = self.enterContext(
            patch("jarvis_app.stage.supervised.open_bus", return_value=nullcontext(self.device.bus))
        )
        self.cancel = Instant()
        self.enterContext(
            patch("jarvis_app.stage.supervised.monotonic", side_effect=lambda: self.cancel.clock)
        )
        self.b = book()
        self.first, self.piano = compile_plan(self.b, show())
        self.note = Segment("单音", (unit(self.b, "key1"),), 96)
        self.confirm = Mock(return_value=True)
        self.log = Path(self.enterContext(TemporaryDirectory())) / "motion.jsonl"

    def send(self, segment=None, input_report=None):
        with self.log.open("w", encoding="utf-8") as out:
            return execute_segment(
                self.b,
                segment or self.first,
                input_report or report(),
                self.cancel,
                out,
                confirm=self.confirm,
            )

    def rows(self):
        return [json.loads(s) for s in self.log.read_text(encoding="utf-8").splitlines()]

    def test_transfer_then_piano(self):
        result = self.send()
        self.assertTrue(result["torque_release_confirmed"])
        self.assertEqual(result["position_after_release"], PARK)
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(len([r for r in self.rows() if r["status"] == "reached"]), 10)
        self.assertEqual(self.device.sync[0], {1: 480, 2: 510})
        self.assertTrue(all(6 not in d for d in self.device.sync))
        self.send(self.piano)
        rows = self.rows()
        self.assertEqual(len([r for r in rows if r["status"] == "reached"]), 56)
        self.assertEqual(len([r for r in rows if r["status"] == "cycle_returned"]), 14)
        self.assertTrue(all(not r.get("acoustic_verification") for r in rows))
        self.assertEqual(self.opener.call_count, 2)
        self.assertFalse(any(self.device.torque.values()))

    def test_denied_and_stale(self):
        self.confirm.return_value = "yes"
        with self.assertRaises(RobotError):
            self.send()
        self.confirm.return_value = True
        old = report()
        old["time_utc"] = (datetime.now(timezone.utc) - timedelta(minutes=8)).isoformat()
        with self.assertRaises(ValueError):
            self.send(input_report=old)

        def expire(*_):
            current.update(time_utc=old["time_utc"])
            return True

        current = report()
        self.confirm.side_effect = expire
        with self.assertRaises(ValueError):
            self.send(input_report=current)
        self.opener.assert_not_called()

    def test_changed_point_rejected_before_confirmation(self):
        original = self.first.units[0]
        tampered = replace(
            original, points=(replace(original.points[0], position=(570,) * 6),) + original.points[1:]
        )
        with self.assertRaises(ValueError):
            self.send(replace(self.first, units=(tampered,)))
        self.confirm.assert_not_called()
        self.opener.assert_not_called()

    def test_bad_start(self):
        self.device.position[1] += 1
        with self.assertRaises(RobotError):
            self.send()
        self.assertEqual(len(self.device.writes), 0)

    def test_first_hold_can_engage_torque(self):
        self.device.on_hold = lambda: self.device.torque.update({1: 1})
        with self.assertRaises(RobotError):
            self.send()
        self.assertEqual([(p[2],p[5]) for p in self.device.writes],[(1,0x2A),(1,0x28)])
        self.assertFalse(any(self.device.torque.values()))
        self.assertTrue(self.rows()[-1]["torque_release_confirmed"])
        self.assertEqual(self.rows()[-1]["hold_torque"],{"1":1})

    def test_partial_hold_and_earlier_axis_are_both_cleaned_up(self):
        def lost_ack():
            if self.device.writes[-1][2] == 2:
                self.device.torque.update({1:1,2:1})
                raise OSError("lost hold acknowledgement")
        self.device.on_hold = lost_ack
        with self.assertRaises(OSError):
            self.send()
        self.assertFalse(any(self.device.torque.values()))
        self.assertTrue(self.rows()[-1]["torque_release_confirmed"])
        self.assertEqual(self.rows()[-1]["last_hold_joint"],2)
        self.assertEqual([p[2] for p in self.device.writes],[1,2,2,1])

    def test_failed_hold_release_is_not_success(self):
        self.device.on_hold = lambda: self.device.torque.update({1:1})
        self.device.reject_release = True
        with self.assertRaisesRegex(RobotError,"释放未确认"):
            self.send()
        self.assertIs(self.rows()[-1]["torque_release_confirmed"],False)
        self.assertEqual(self.rows()[-1]["unconfirmed_joints"],[1])

    def test_lost_hold_readback_attempts_release_without_claiming_success(self):
        def lost_read():
            self.device.torque[1] = 1
            self.device.lose_reply = (1,0x28)
        self.device.on_hold = lost_read
        with self.assertRaises(RobotError):
            self.send()
        self.assertEqual(self.device.torque[1],0)
        self.assertIs(self.rows()[-1]["torque_release_confirmed"],False)
        self.assertEqual([p[2] for p in self.device.writes],[1,1])

    def test_drop_in_voltage_logged_and_released(self):
        self.device.on_delta = lambda: self.device.voltage.update({4: 48})
        with self.assertRaises(RobotError):
            self.send()
        row = self.rows()[-1]
        self.assertEqual(row["lowest_voltage_v"], 4.8)
        self.assertEqual(row["status"], "failed")
        self.assertTrue(row["torque_release_confirmed"])
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(len(self.device.sync), 1)

    def test_timeout_during_approach(self):
        self.device.follow = False
        with self.assertRaisesRegex(RobotError, "超时"):
            self.send(self.note)
        self.assertFalse(any(self.device.torque.values()))
        self.assertEqual(len(self.device.sync), 1)
        self.assertEqual(self.rows()[-1]["phase"], "key1_up")

    def test_cancel_mid_enable_and_jaw_after(self):
        self.device.on_enable = self.cancel.set
        with self.assertRaises(Cancelled):
            self.send()
        self.assertFalse(any(self.device.torque.values()))
        self.assertFalse(self.device.sync)
        self.cancel.clear()
        self.device.on_enable = None
        self.device.on_delta = lambda: self.cancel.set() if self.device.position[6] != 500 else None
        with self.assertRaises(Cancelled):
            self.send()
        self.assertEqual(self.device.position[6], 520)
        self.assertFalse(any(self.device.torque.values()))
        self.assertTrue(self.rows()[-1]["torque_release_confirmed"])

    def test_release_failure_blocks_success(self):
        self.device.reject_release = True
        with self.assertRaisesRegex(RobotError, "释放未确认"):
            self.send(self.note)
        self.assertFalse(self.rows()[-1]["torque_release_confirmed"])
        self.assertEqual(self.rows()[-1]["status"], "failed")

    def test_partial_write_and_drift(self):
        self.device.partial = True
        with self.assertRaisesRegex(RobotError, "写入不完整"):
            self.send()
        self.assertFalse(any(self.device.torque.values()))
        self.device.position.update(dict.fromkeys(range(1, 7), 500))
        self.device.partial = False
        self.device.on_delta = lambda: self.device.position.update({3: 519})
        with self.assertRaisesRegex(RobotError, "偏离"):
            self.send()
        self.assertFalse(any(self.device.torque.values()))

    def test_reject_jaw_and_other_joint_together(self):
        for invalid in ({1: 520, 6: 510}, {True: 500}, {7: 500}, {1: 2000}, {}):
            with self.assertRaises(ValueError):
                self.device.bus.set_taught_targets(invalid)
        self.assertFalse(self.device.writes)
