"""Fixed desk sequence. No camera, serial, or motor commands in this module."""
from dataclasses import dataclass

from .chess_music import EMPTY, Game, WIN, OTHER, decide_move, judge, put
from .stage.music import phrase

SONGS = {"X": WIN, "O": OTHER, "draw": phrase((1, 3, 2, 1), "握手言和")}


@dataclass(frozen=True)
class Stroke:
    cell: int
    # The actual endpoints are supplied by the calibrated cell routine.
    width_fraction: float = .25


def run_round(desk):
    """Synchronous adapter. Any exception aborts without blind recovery moves.

    The caller owns cancellation, torque monitoring and cleanup. Each required
    check must explicitly succeed. Symbols from real ink are O and X (dash).
    """
    def require(ok, message):
        if ok is not True:
            raise ValueError(message)

    def scan(area):
        # Adapter checks the current view first. At most one taught J1 rescan.
        if desk.visible(area) is not True:
            require(desk.scan_j1(area), "未确认扫视姿态")
            require(desk.visible(area), "扫视后仍看不清" + area)

    def observe():
        scan("board")
        board = tuple(desk.read_marks())
        judge(board)
        return board

    game = Game()
    require(desk.observe_empty_jaw(), "未到达空爪观察位")
    require(observe() == EMPTY, "开局需要空棋盘")
    strokes = []
    while not game.outcome[0]:
        require(desk.wait_for_human(), "未确认人已落子并离开运动区")
        game.observe(observe())
        if game.outcome[0]:
            break
        cell, _ = decide_move(game.board)
        game.suggest(cell)
        stroke = Stroke(cell)
        require(desk.prepare(stroke), "缺少目标格笔画路径")
        require(observe() == game.board, "取笔前棋局变化")
        scan("pen")
        require(desk.pen_aligned(), "未确认笔在已示教取笔区")
        require(desk.pick(), "未确认夹稳")
        require(desk.draw(stroke), "笔画未完成")
        require(desk.put_back(), "未确认放笔")
        require(desk.observe_empty_jaw(), "未回到空爪观察位")
        game.observe(observe())
        strokes.append(cell)
    result = game.outcome[0]
    score = SONGS[result]
    scan("piano")
    for key, beats in zip(score.keys, score.beats, strict=True):
        require(desk.play_verified(key, beats, score.bpm), "琴键发声未确认")
    return dict(result=result, moves=[i+1 for i in game.moves],
                verified_dashes=[i+1 for i in strokes], keys=list(score.keys))


class MockDesk:
    """Paper and robot simulation. Human moves are one-based for the CLI."""
    def __init__(self, moves):
        self.moves = iter(moves)
        self.paper = EMPTY
        self.holding = False
        self.view = None
        self.events = []

    def observe_empty_jaw(self):
        if self.holding:
            return False
        self.events.append("observe")
        self.view = "board"
        return True

    def visible(self, area):
        return self.view == area

    def scan_j1(self, area):
        self.events.append("scan_"+area)
        self.view = area
        return True

    def read_marks(self):
        return self.paper

    def wait_for_human(self):
        self.paper = put(self.paper, next(self.moves, 0)-1, "O")
        return True

    def prepare(self, stroke):
        self.events.append("plan")
        return not self.paper[stroke.cell]

    def pen_aligned(self):
        return self.view == "pen"

    def pick(self):
        self.events.append("pick")
        self.holding = True
        return True

    def draw(self, stroke):
        if not self.holding:
            return False
        self.events.append("dash")
        self.paper = put(self.paper, stroke.cell, "X")
        return True

    def put_back(self):
        self.events.append("release")
        self.holding = False
        return True

    def play_verified(self, key, beats, bpm):
        self.events.append("play")
        return not self.holding and self.view == "piano"


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="仅离线模拟空爪观察、短横和演奏")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--human", nargs="+", type=int, default=[1,9,2])
    args = parser.parse_args()
    print(json.dumps(dict(mode="mock", **run_round(MockDesk(args.human))),ensure_ascii=False))
