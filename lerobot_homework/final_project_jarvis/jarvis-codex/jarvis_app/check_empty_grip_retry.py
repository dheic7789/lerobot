"""空夹恢复的离线桩测试：不起硬件，只验证调用顺序与状态变化。"""
import unittest
from threading import Event

import jarvis_app.plane_desk as pd
from jarvis_app.stage.recipe import Point


class _Motion:
    piece_grip = None
    low = 7.4

    def __init__(self, calls):
        self.calls = calls

    def stationary(self, **_):
        return (100, 200, 300, 400, 500, 398)

    def reach(self, point, index, **_):
        self.calls.append(("reach", point.name, point.position))

    def trim_observe_pose(self, nominal):
        return nominal


class _Adapter(pd.VisualPlanePieceAdapter):
    """只覆盖硬件相关方法，保留 release_after_empty_grip 的真实逻辑。"""
    def __init__(self, calls, location):
        self.calls = calls
        self.motion = _Motion(calls)
        self.holding = False
        self.location = location
        self.empty_jaw = 500
        self.cancel = Event()
        self.output = None
        self.book = type("B", (), {"observe_pose": (1, 2, 3, 4, 5, 6)})()

    def _emit_status(self, text):
        self.calls.append(("say", text))


def _plan():
    return {
        "pickup": [
            Point("obs", (1, 1, 1, 1, 1, 500)),
            Point("hover", (2, 2, 2, 2, 2, 500)),
            Point("down", (3, 3, 3, 3, 3, 500)),
            Point("close", (3, 3, 3, 3, 3, 400)),
        ],
        "src_hover": (2, 2, 2, 2, 2, 500),
    }


class EmptyGripRecovery(unittest.TestCase):
    def setUp(self):
        pd.journal = lambda *a, **k: None

    def test_reopens_jaw_then_reverses_path(self):
        calls = []
        adapter = _Adapter(calls, "source_hover")
        adapter.release_after_empty_grip(_plan())
        reaches = [c for c in calls if c[0] == "reach"]
        # 第一步：只松爪，J1–J5 保持下探位，J6 回示教张开位
        self.assertEqual(reaches[0][1], "piece_src_reopen")
        self.assertEqual(reaches[0][2], (100, 200, 300, 400, 500, 500))
        # 之后沿来路反向：hover → obs
        self.assertEqual([r[1] for r in reaches[1:]], ["hover", "obs"])
        self.assertEqual(adapter.location, "board")
        self.assertFalse(adapter.holding)

    def test_rejects_wrong_location(self):
        calls = []
        adapter = _Adapter(calls, "piece_up_hold")
        with self.assertRaises(ValueError):
            adapter.release_after_empty_grip(_plan())
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
