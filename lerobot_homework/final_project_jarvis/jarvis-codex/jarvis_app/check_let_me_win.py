"""让棋功能的离线测试：不连接机械臂、相机或麦克风。"""
import unittest

from .chess_music import decide_move
from .let_me_win import Mercy, is_mercy_request, choose_with_mercy


class MercyRules(unittest.TestCase):
    def test_request_requires_two_moves(self):
        m = Mercy()
        self.assertFalse(m.request(0)[0])
        self.assertFalse(m.request(1)[0])
        self.assertTrue(m.request(2)[0])
        self.assertTrue(m.armed)

    def test_only_once_per_game(self):
        m = Mercy()
        self.assertTrue(m.request(2)[0])
        m.consume()
        ok, text = m.request(4)
        self.assertFalse(ok)
        self.assertIn("已经让过", text)

    def test_reset_restores_mercy(self):
        m = Mercy()
        m.request(2); m.consume()
        self.assertFalse(m.available)
        m.reset()
        self.assertTrue(m.available)


class MercySpeech(unittest.TestCase):
    def test_matches_common_phrases(self):
        for text in ("可不可以让我一步", "能不能让着我点", "放点水吧", "求饶了",
                     "可不可以 让我一步", "让我一下，好不好"):
            self.assertTrue(is_mercy_request(text), text)

    def test_ignores_unrelated_or_negative(self):
        for text in ("", "你用蓝色", "不要让我", "我来一步", "五乘五"):
            self.assertFalse(is_mercy_request(text), text)


class MercyChoice(unittest.TestCase):
    def test_identical_to_original_when_not_armed(self):
        boards = [
            ("O", "", "", "", "", "", "", "", ""),
            ("O", "O", "", "", "X", "", "", "", ""),
            ("O", "", "", "", "X", "", "", "O", ""),
        ]
        for board in boards:
            m = Mercy()
            self.assertEqual(choose_with_mercy(board, m), decide_move(board))

    def test_mercy_skips_block_when_armed(self):
        # 玩家即将在顶行连三；正常 AI 必须堵 2 号格
        board = ("O", "O", "", "", "X", "", "", "", "")
        self.assertEqual(decide_move(board)[0], 2)
        m = Mercy()
        m.request(4)
        index, why = choose_with_mercy(board, m)
        self.assertNotEqual(index, 2)
        self.assertEqual(why, "让你一步")
        self.assertFalse(m.armed)

    def test_mercy_still_wins_when_it_can(self):
        # 自己能连三时，让棋也不放过胜利（O 先手，O 数 = X 数 + 1）
        board = ("X", "X", "", "O", "O", "", "", "", "O")
        m = Mercy()
        m.request(5)
        self.assertEqual(choose_with_mercy(board, m)[0], 2)

    def test_mercy_can_let_human_win_next_move(self):
        # 玩家 O 有顶行双威胁，AI 让一手后玩家下一手必胜
        board = ("O", "O", "", "X", "X", "", "", "", "O")
        m = Mercy()
        m.request(5)
        index, _ = choose_with_mercy(board, m)
        self.assertNotEqual(index, 2)
        after = list(board); after[index] = "X"
        self.assertEqual(after[2], "")
        after[2] = "O"
        self.assertEqual(after[0] + after[1] + after[2], "OOO")


if __name__ == "__main__":
    unittest.main(verbosity=2)
