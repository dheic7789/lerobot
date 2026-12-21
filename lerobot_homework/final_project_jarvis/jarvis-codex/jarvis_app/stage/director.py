"""A conversational director, with typed clarification and single-use plans."""

import re
from dataclasses import dataclass, replace
from random import Random
from threading import Event, Lock
from time import monotonic

from ..agent import MockProvider
from ..robot import check_cancel
from . import arranger, language, programs
from .model import Answer, Board, Move, Plan, Transfer
from .music import COLOR_KEYS, compose, phrase, standard, variation
from .rehearsal import rehearse


@dataclass(frozen=True)
class Question:
    actions: tuple
    index: int
    reason: str
    need: str
    prompt: str
    preview: bool
    expires: float
    choices: tuple[int, ...] = ()


def _clarify(question, text):
    """An answer selects one of the actual candidates, not an arbitrary new target."""
    if not question or monotonic() > question.expires:
        return None
    actions = list(question.actions)
    item = actions[question.index]
    if question.need == "bin":
        m = language.POSE_REPLY.fullmatch(text)
        if text in (
            "你选",
            "你决定",
            "你自己决定",
            "你来决定",
            "你自己选",
            "选个空盒",
            "就近放",
            "都可以",
            "随便",
        ):
            destination = "自动"
        elif m:
            destination = m["box"]
        else:
            return None
        actions[question.index] = replace(item, bin=destination)
    else:
        side = re.fullmatch(
            r"(?:就|选|要|夹|拿)?(?:最)?(?P<side>左|右)(?:侧|边|手边)?的?(?:那|这)?(?:一)?(?:颗|个|块)?",
            text,
        )
        number = re.fullmatch(r"(?:选|要|夹|拿)?第?([一二三123])(?:号位?|个|颗|块)?", text)
        if side:
            which = str(question.choices[0 if side["side"] == "左" else -1])
        elif number:
            chosen = language.number(number[1])
            if chosen not in question.choices:
                raise ValueError("所选位置与候选物品不符，请重新指定。")
            which = str(chosen)
        elif text in ("全部", "都要", "全都要", "都夹", "全选", "都放进去"):
            which = "all"
        else:
            return None
        actions[question.index] = replace(
            item, target=replace(item.target, which=which, candidates=question.choices)
        )
    return tuple(actions)


def _score(action, board, rng):
    kind, style = action.kind, action.style
    if kind == "原创":
        return compose(rng, action.count, style, action.notes, allowed=action.allowed)
    if kind == "简谱":
        return phrase(action.notes, style=style)
    if kind == "画面原创":
        pieces = [p for _, p in action.subject.matches(board)]
        if not pieces:
            raise ValueError("没有找到作为主题的物品。请重新选择主题或桌面。")
        motif = tuple(COLOR_KEYS[p.color] for p in pieces)
        song = compose(rng, action.count, style, motif)
        beats = tuple(0.5 if p.shape == "球" else 1.5 for p in pieces)
        return replace(
            song,
            name="桌面变奏 · " + "→".join(p.label for p in pieces),
            beats=beats + song.beats[len(beats) :],
        )
    if kind == "小星星节选":
        score = standard("小星星全曲", style)
        return replace(
            score,
            name=f"小星星前 {action.count} 音",
            keys=score.keys[: action.count],
            beats=score.beats[: action.count],
        )
    if kind == "小星星第一句":
        star = standard("小星星", style)
        return replace(star, name=kind, keys=star.keys[:7], beats=star.beats[:7])
    if kind in ("颜色顺序", "颜色反序", "球色顺序", "球色反序"):
        colors = [p.color for _, p in board.items if kind.startswith("颜色") or p.shape == "球"]
        if not colors:
            raise ValueError("按这个顺序收好物品后，已经没有可用的颜色。请换一首曲子。")
        if kind.endswith("反序"):
            colors.reverse()
        return phrase(tuple(COLOR_KEYS[c] for c in colors), "色彩乐句 · " + "→".join(colors), style)
    return standard(kind, style)


def resolve(actions, start, reason, preview, rng):
    """Resolve references against the state expected after each successful operation."""
    board, steps = start, []
    for i, action in enumerate(actions):
        if isinstance(action, Move):
            target = action.target
            choices = target.matches(board)
            if not choices:
                raise ValueError(f"当前取物位没有符合条件的{target.label}。整套任务暂不执行。")
            if len(choices) > 1 and target.which != "all":
                candidates = "、".join(f"{i} 号位的{p.label}" for i, p in choices)
                return Question(
                    actions,
                    i,
                    reason,
                    "object",
                    f"有{candidates}。要哪一个？可以说「右边那个」「选 1 号位」或「都要」。",
                    preview,
                    monotonic() + 90,
                    tuple(slot for slot, _ in choices),
                )
            if not action.bin:
                return Question(
                    actions,
                    i,
                    reason,
                    "bin",
                    f"把{target.label}放进哪个盒子？请说「左盒」「右盒」或「你决定」。",
                    preview,
                    monotonic() + 90,
                )
            if target.which == "easy":
                reason += "我优先选平边方块，实际夹取仍要核对尺寸和材质。"
            for slot, piece in choices:
                destination = action.bin
                if destination == "自动":
                    if board.left and board.right:
                        raise ValueError("两盒都已有物品，请先清空盒子或明确指定目标。")
                    destination = "右" if board.left or (slot == 3 and not board.right) else "左"
                    reason += f"已为 {slot} 号位选了空的{destination}盒。"
                move = Transfer(slot, piece, destination)
                steps.append(move)
                board = board.after(move)
        else:
            song = _score(action, board, rng)
            if action.kind.startswith(("球色", "颜色")):
                reason += "按取物后留下的颜色演奏，红、绿、蓝分别为 1、3、5。"
            if action.kind == "画面原创":
                reason += "开头取自桌面，红绿蓝对应 1、3、5，球半拍，方块一拍半。"
            if song.original:
                reason += "按主题、变化和收尾生成旋律。"
            if song.allowed:
                reason += "只用你选定的琴键，变奏也遵守这一限制。"
            steps.append(song)
    if any(isinstance(s, Transfer) for s in steps) and len(steps) > 1:
        reason += "前一步放置成功才继续。"
    return Plan(start, tuple(steps), reason or "已核对这次任务。", preview=preview)


def _edit(text, previous, last, rng):
    replay = text in ("再弹一遍", "再弹一次", "重复上一首", "再来一遍刚才的曲子")
    style = re.fullmatch(
        rf"(?:把曲子|把音乐|把旋律)?(?:换成|改成|稍微|再)?(?P<s>{language.STYLE})(?:一点儿?|一些|点|些)?",
        text,
    )
    another = text in ("换一首", "重新创作", "再写一首", "换一段", "换个旋律")
    vary = text in ("保留开头,换个结尾", "换个结尾", "换个结尾保留开头", "来个变奏")
    replace_song = re.fullmatch(
        r"(?:把)?(?:最后的|后面|曲子|音乐|最后一首|最后)?(?:改成|换成)(?:弹|演奏)?(小星星|欢乐颂|音阶)",
        text,
    )
    bin_edit = re.fullmatch(r"(?:改成|改|换成)(?:放进|放到|放)?([左右])(?:边的?)?盒子?", text)
    if replay:
        if last is None:
            raise ValueError("当前还没有完整弹完的曲子。")
        return (last,), "只重弹刚才的乐句。"
    if bin_edit:
        if not previous or sum(isinstance(s, Transfer) for s in previous.steps) != 1:
            raise ValueError("请在只有一次取物的待确认方案中修改盒子。")
        return (replace(previous.steps[0], bin=bin_edit[1]),) + previous.steps[1:], "已修改放置目标。"
    if not (style or another or vary or replace_song):
        return None
    score = previous.score if previous else last
    if not score:
        raise ValueError("没有可修改的乐曲。请先说明要弹什么。")
    if style:
        score = score.restyle(language.STYLES[style["s"]])
    elif replace_song:
        proposed = standard(replace_song[1], score.style)
        if score.allowed and not set(proposed.keys).issubset(score.allowed):
            raise ValueError("新曲目超出刚才限定的琴键。请重新指定可用键或换一段原创。")
        score = replace(proposed, allowed=score.allowed)
    else:
        score = variation(score, rng, keep_start=vary)
    prefix = previous.steps[:-1] if previous else ()
    return prefix + (
        score,
    ), "已更新乐曲，请重新核对。" if not prefix else "保留前面的取物步骤，仅修改乐曲。"


class Director:
    """No motion during language interpretation. An observation invalidates every pending answer."""

    def __init__(self, *, provider=None, seed=None, board=None):
        self.provider = provider or MockProvider()
        self.rng = Random(seed)
        self.board = board if board is not None else Board.from_labels("红球", "绿方块", "蓝球")
        self.pending = self.question = self.last_score = None
        self.programs: dict[str, programs.Program] = {}
        self.uncertain = False
        self._lock = Lock()

    def discard(self):
        with self._lock:
            self.pending = self.question = None

    def observe(self, board):
        with self._lock:
            self.pending = self.question = None
            if not isinstance(board, Board):
                raise ValueError("需要明确的桌面。")
            self.board = board
            self.uncertain = False

    def ask(self, raw, cancel=None):
        cancel = cancel or Event()
        with self._lock:
            previous, question = self.pending, self.question
            self.pending = self.question = None
            check_cancel(cancel)
            try:
                text = language.clean(raw)
                answer = self._interpret(text, previous, question, cancel)
            except ValueError as error:
                return Answer(str(error))
            check_cancel(cancel)
            if isinstance(answer, Question):
                self.question = answer
                return Answer(answer.prompt)
            if isinstance(answer, Plan):
                if not answer.preview:
                    self.pending = answer
                return Answer(("仅供预览。\n" if answer.preview else "") + answer.describe(), answer)
            return answer

    def _interpret(self, text, previous, question, cancel):
        if text in ("取消", "取消任务", "算了", "停止", "别动", "不动", "不要动", "清空"):
            return Answer("已取消待确认任务。")
        if text in ("确认", "执行", "确定", "开始", "确认执行", "没问题", "好", "继续"):
            return Answer("文字不能代替确认按钮。请重新规划并核对。")
        if self.uncertain:
            return Answer("物品位置尚未确认，请重置或重新核对桌面。")
        program = programs.dispatch(text, self.programs)
        if isinstance(program, Answer):
            return program
        if program:
            return self._plan(program.task, f"节目「{program.name}」。")
        if query := (
            language.COUNT_QUERY.fullmatch(text)
            or language.COUNT_OBJECT.fullmatch(text)
            or language.PRESENCE.fullmatch(text)
        ):
            target = language.target(query["what"])
            return Answer(f"取物位上有 {len(target.matches(self.board))} 个{target.label}。")
        if language.QUESTION.fullmatch(text):
            return Answer(self.board.describe())
        if text in ("为什么", "为什么这么做", "为什么选它", "为什么这样安排", "为什么这么选"):
            return (
                Answer(
                    previous.reason + " 已撤下执行选项，可修改指令后重新规划。",
                    replace(previous, preview=True),
                )
                if previous
                else Answer("请先告诉我想完成什么任务。")
            )
        polite = re.fullmatch(r"(?:你)?(?:可以|能|能不能|可不可以)(.+?)(?:吗|么)?[?]?", text)
        if polite:
            idea = language.clean(polite[1])
            language.parse(idea)
            return Answer("能在模拟桌面中预演。请核对后发送「" + idea + "」。", suggestion=idea)
        if text in ("你会什么", "帮助", "能做什么", "你能做什么", "帮助?"):
            return Answer(
                "能夹球和方块、按颜色选择乐句、弹小星星，也能即兴作曲。试试「弹一段轻快的原创旋律」。"
            )
        if text in ("刚才弹了什么", "上一首是什么", "刚才的简谱", "刚才弹了什么?"):
            return Answer(
                self.last_score.describe() + "\n" + " ".join(map(str, self.last_score.keys))
                if self.last_score
                else "还没有完整弹完一首。"
            )
        actions = _clarify(question, text)
        if actions:
            return resolve(actions, self.board, question.reason, question.preview, self.rng)
        edit = _edit(text, previous, self.last_score, self.rng)
        if edit:
            steps, reason = edit
            return Plan(self.board, steps, reason)
        try:
            task = language.parse(text)
        except ValueError:
            if (
                self.provider.name != "deepseek"
                or not arranger.eligible(text)
                or language.PREVIEW.match(text)
            ):
                raise
            suggestion = arranger.arrange(self.provider, text, self.board, cancel)
            # A model can only suggest a new, locally parseable command. It
            # cannot fill the execution slot or iterate on an ambiguous turn.
            language.parse(language.clean(suggestion))
            return Answer(
                "DeepSeek 建议「" + suggestion + "」。请核对含义，需要时点「填入建议」再发送。",
                suggestion=suggestion,
            )
        return self._plan(task)

    def _plan(self, task, reason=""):
        actions = task.actions
        if task.condition:
            ok, evaluation = task.condition.evaluate(self.board)
            reason += evaluation
            if not ok:
                actions = task.otherwise
        if not actions:
            return Answer(reason + "保持不动。")
        return resolve(actions, self.board, reason, task.preview, self.rng)

    def run(self, plan, cancel, notify, **options):
        with self._lock:
            if (
                plan is None
                or self.pending is not plan
                or plan.start != self.board
                or plan.preview
                or self.uncertain
            ):
                raise ValueError("任务已失效，请按新桌面重新规划。")
            self.pending = self.question = None
            try:
                result = rehearse(plan, cancel, notify, **options)
            except Exception:
                self.uncertain = any(isinstance(s, Transfer) for s in plan.steps)
                raise
            self.board = result.board
            self.uncertain = result.uncertain_board
            if result.status == "done" and plan.score:
                self.last_score = plan.score
            return result
