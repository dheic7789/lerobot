"""Offline teaching and compilation tests. Only fabricated readings."""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ..check_arm_route import snapshot
from . import recipe, sheet, teaching
from .director import Director

RANGES = {i: (400, 600) for i in range(1, 7)}
DIGEST = "a" * 64
PARK = (500,) * 6


def report(pose=PARK):
    result = snapshot(DIGEST)
    result["time_utc"] = datetime.now(timezone.utc).isoformat()
    for row, value in zip(result["snapshot"]["joints"], pose, strict=True):
        row["position_steps"] = value
    return result


def teaching_data():
    poses = {
        "park": PARK,
        "pad1_ball_up": (480, 510, 500, 500, 500, 500),
        "pad1_ball_open": (480, 525, 500, 500, 500, 500),
        "pad1_ball_hold": (480, 525, 500, 500, 500, 520),
        "left_up": (460, 510, 500, 500, 500, 500),
        "left_open": (460, 525, 500, 500, 500, 500),
    }
    for k in range(1, 8):
        poses[f"key{k}_up"] = (480 + k * 6, 490, 500, 500, 500, 500)
        poses[f"key{k}_down"] = (480 + k * 6, 475, 500, 500, 500, 500)
    return teaching.build(((n, report(p)) for n, p in poses.items()), RANGES, DIGEST)


def book():
    return teaching.parse_book(teaching_data(), RANGES, DIGEST)


def show():
    return Director(seed=22).ask("如果有红球就把它放进左盒，再弹小星星").plan


class Recipe(unittest.TestCase):
    def test_on_site_wait_budget_is_not_the_synthesized_tempo(self):
        plan = show()
        self.assertAlmostEqual(recipe.lower_bound(plan), 6 + 16 * 2.88)
        self.assertIn("52.1 秒", recipe.checklist(plan))
        d = Director(seed=22)
        self.assertAlmostEqual(recipe.lower_bound(d.ask("弹135").plan), 3 * 2.88)
        half = d.ask("只用135，编一段4个音的欢快旋律").plan
        self.assertAlmostEqual(recipe.lower_bound(half), 2 * 2.4 + 3 * 2.88)
        self.assertGreater(recipe.lower_bound(half), half.score.duration)

    def test_round_trip_and_complete_path(self):
        plan = show()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "song.json"
            sheet.save(path, plan)
            task = sheet.load(path)
            self.assertEqual(sheet.document(task), sheet.document(plan))
            with self.assertRaises(ValueError):
                sheet.save(path, plan)
        first, second = recipe.compile_plan(book(), task)
        self.assertEqual(first.units[0].name, "pad1_ball_left")
        points = first.units[0].points
        self.assertEqual(len(points), 10)
        self.assertEqual(
            [p.position[5] for p in points], [500, 500, 520, 520, 520, 520, 520, 500, 500, 500]
        )
        self.assertEqual(points[-1].position, PARK)
        self.assertEqual(len(second.units), 14)
        self.assertEqual(sum(len(u.points) for u in second.units), 56)
        for key, unit in zip(plan.score.keys, second.units, strict=True):
            self.assertEqual(unit.name, f"key{key}")
            self.assertEqual(unit.points[-1].position, PARK)
            self.assertEqual(unit.points[0], unit.points[2])
            self.assertTrue(all(point.position[5] == 500 for point in unit.points))

    def test_missing_late_key_rejects_earlier_transfer(self):
        data = teaching_data()
        del data["poses"]["key2_down"]
        with self.assertRaisesRegex(ValueError, "key2_down"):
            recipe.compile_plan(teaching.parse_book(data, RANGES, DIGEST), show())

    def test_no_untrusted_fields(self):
        for score in (
            {"keys": [1, 2], "beats": [1], "bpm": 120},
            {"keys": [True], "beats": [1], "bpm": 96},
            {"keys": [1], "beats": [1], "bpm": True},
            {"file": "not permitted"},
        ):
            with self.assertRaises(ValueError):
                sheet.parse({**sheet.document(show()), "music": score})
        for bad in (
            dict(raw_steps=[]),
            dict(version=True),
            dict(pads=[None] * 3),
            dict(transfers=[{"slot": 1, "box": "左"}] * 2),
            dict(transfers=[{"slot": True, "box": "左"}]),
        ):
            with self.assertRaises(ValueError):
                sheet.parse({**sheet.document(show()), **bad})

    def test_bad_or_mixed_readings(self):
        for pose in ((401, 500, 500, 500, 500, 500), (500, 500, 500, 500, 500, 530)):
            with self.assertRaises(ValueError):
                teaching.build([("park", report()), ("key1_down", report(pose))], RANGES, DIGEST)
        for change in ({"port": "COM98"}, {"status": "needs_attention"}, {"motion_enabled": True}):
            with self.assertRaises(ValueError):
                teaching.build([("park", report()), ("key1_up", {**report(), **change})], RANGES, DIGEST)
        with self.assertRaises(ValueError):
            teaching.build([("park", report()), ("park", report())], RANGES, DIGEST)

    def test_bad_hold_or_long_delta(self):
        for name, axis, n in (
            ("pad1_ball_hold", 1, 515),
            ("pad1_ball_hold", 5, 550),
            ("left_up", 0, 410),
            ("key1_down", 1, 490),
        ):
            with self.subTest(name=name, axis=axis), self.assertRaises(ValueError):
                data = teaching_data()
                data["poses"][name][axis] = n
                recipe.compile_plan(teaching.parse_book(data, RANGES, DIGEST), show())

    def test_park_binding_and_no_preview_export(self):
        with self.assertRaises(ValueError):
            book().live_match(report((501, 500, 500, 500, 500, 500)))
        with self.assertRaises(ValueError):
            sheet.document(Director().ask("只预览弹小星星").plan)
