"""开局配色。只在本机解析颜色，不把转写文本交给运动控制。"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import json
import math
import os
import re
import sys

from .hearing import AudioUnavailable, Hearing, load_hearing
from .piece_vision import validate_piece_profile
from .robot import check_cancel
from .connect_k import Settings, split_command


COLORS = {
    "红": "#D4473A", "蓝": "#255BC6", "绿": "#15804B", "黄": "#D09800",
    "紫": "#8041B9", "橙": "#DE6216", "粉": "#DD4988", "黑": "#202633",
    "青": "#008D9D", "棕": "#895533",
}
_COLOR = "[" + "".join(COLORS) + "]"
_LIST = rf"{_COLOR}色?(?:(?:和|跟|与|还有|以及|加)?{_COLOR}色?)*"
_CLAUSE = re.compile(
    r"(?:请|让)?(我方|我|你方|你)?(?:的棋子|的)?(?:就|来)?(?:选择|使用|用|选|拿|执|是|要)?"
    rf"({_LIST})(?:的)?(?:(?:作为|当作|做|当)?(?:棋子|纸团|棋))?"
)


class AmbiguousColors(ValueError):
    """没有给出颜色归属，不能改动当前配色。"""


@dataclass(frozen=True)
class Choice:
    robot: str = ""
    human: str = ""
    extra: tuple[str, ...] = ()
    human_extra: tuple[str, ...] = ()

    def __post_init__(self):
        for first, rest in ((self.robot,self.extra),(self.human,self.human_extra)):
            if not isinstance(rest, tuple) or (rest and not first):
                raise ValueError("棋子配色格式无效")
            names = (first, *rest) if first else ()
            if any(c not in COLORS for c in names):
                raise ValueError("请使用支持的棋子颜色")
            if len(set(names)) != len(names):
                raise ValueError("同一方的颜色不能重复")
        if set(self.human_colors).intersection(self.robot_colors):
            raise ValueError("双方不能使用同一种颜色")
        if len(self.robot_colors) == len(COLORS) or len(self.human_colors) == len(COLORS):
            raise ValueError("请为对方留至少一种颜色")

    @classmethod
    def teams(cls, human, robot):
        return cls(robot[0] if robot else "", human[0] if human else "",
                   tuple(robot[1:]), tuple(human[1:]))

    @property
    def human_colors(self) -> tuple[str, ...]:
        return (self.human, *self.human_extra) if self.human else ()

    def update(self, new):
        """只说一方时只替换该方，允许分两次报色。"""
        return Choice.teams(new.human_colors or self.human_colors,
                            new.robot_colors or self.robot_colors)

    @property
    def robot_colors(self) -> tuple[str, ...]:
        return (self.robot, *self.extra) if self.robot else ()

    @property
    def label(self):
        human = "、".join(c + "色" for c in self.human_colors) or ("异色或画圈" if self.robot else "原设置")
        robot = "、".join(c + "色" for c in self.robot_colors) or "原设置"
        return f"你用{human}，JARVIS 用{robot}"


def parse_choice(text: str) -> Choice:
    s = re.sub(r"[\s，。,.！!、：:；;]", "", text.lower())
    s = s.replace("贾维斯", "你").replace("jarvis", "你").replace("机械臂", "你").replace("机器人", "你")
    s = s.replace("橘色", "橙色").replace("粉红色", "粉色")
    # 只对完整无角色短句使用顺序规则，绝不拆分三色以上的无主语指令。
    bare = _CLAUSE.fullmatch(s)
    if bare and not bare[1]:
        names = re.findall(_COLOR, bare[2])
        if len(names) > 2:
            raise AmbiguousColors("三色以上需要说明归属")
        return Choice(human=names[0] if len(names)==2 else "", robot=names[-1])
    roles = {}
    pos = 0
    while pos < len(s):
        match = _CLAUSE.match(s, pos)
        if not match:
            raise ValueError("没听清配色，请说“你用蓝色”或“我用红色，你用蓝色”")
        role, group = match.groups()
        names = tuple(re.findall(_COLOR, group))
        key = "human" if role in ("我", "我方") else "robot"
        if not role and "我" not in s and "你" not in s:
            raise ValueError("没听清配色，请重新说出颜色")
        if key in roles or not role:
            raise AmbiguousColors("请分别说明我和你各用什么颜色")
        roles[key] = names
        pos = match.end()
    if not roles:
        raise ValueError("没有听到颜色，请再试一次")
    return Choice.teams(roles.get("human",()), roles.get("robot",()))


def parse_setup(text):
    n,k,rest=split_command(text)
    if n is None and k is None:
        return parse_choice(text)
    return Settings(n,k,parse_choice(rest) if rest else None)


def validate_palette(raw):
    if not isinstance(raw, dict) or any(name not in COLORS for name in raw):
        raise ValueError("棋子色库格式无效")
    return {name: validate_piece_profile(profile, f"{name}色样本") for name, profile in raw.items()}


def apply_choice(book, choice: Choice):
    if choice == Choice():
        return book
    ref = book.piece_grasp
    if ref is None:
        raise ValueError("请先在 P1 保存棋子抓取参考")
    for name in (*choice.robot_colors, *choice.human_colors):
        if name and name not in book.piece_palette:
            raise ValueError(f"还没采集{name}色，请先在 P1 的「语音色库」框选样本")
    robot = book.piece_palette.get(choice.robot, ref.robot_profile)
    human = book.piece_palette.get(choice.human)
    robots = [robot, *(book.piece_palette[name] for name in choice.extra)]
    humans = [book.piece_palette[name] for name in choice.human_colors]
    for r in robots:
        for h in humans:
            if math.dist(r["lab"],h["lab"]) <= max(r["color_tol"], h["color_tol"]):
                raise ValueError("双方样本颜色过近，请换色或重新采样")
    for profiles in (robots, humans):
        for i, profile in enumerate(profiles):
            if any(math.dist(profile["lab"], other["lab"]) < 10 for other in profiles[:i]):
                raise ValueError("同一方的两种色样过近，请重新采样")
    return replace(book, piece_grasp=replace(ref, robot_profile=robot, human_profile=human))


VAD_OPTIONS = {"JARVIS_VAD_MAX_DURATION_S":"15", "JARVIS_VAD_SILENCE_TIMEOUT_S":"1.8",
               "JARVIS_VAD_PRE_ROLL_S":"0.5"}


class _ColorVocabulary:
    """只给井字棋的本地解码器设置词表。保留否定、未知词，避免强制映射成颜色。"""
    def __init__(self, vosk):
        self.vosk = vosk
        self.Model = vosk.Model
        self.SetLogLevel = vosk.SetLogLevel
        phrases = ["我 用","你 用","机械臂 用","机器人 用","我 选","你 选","我 要","你 要",
                   "我 的","你 的","我方","你方","是","选择","使用","和","还有","与","加","跟",
                   "棋子","纸团","当","的","不","不要","白色","灰色","橘色","粉红色","[unk]"]
        numbers="二 两 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九".split()
        phrases += ["我们 玩","来 一局","我 要 玩","的 棋盘","棋盘 大小","获胜 条件 是",
                    "子 连胜","子 连","个 连 起来 就 赢","个 连成 一 条 线","连成 一 线",
                    "棋盘","连","连线","连胜","连成","获胜","胜","赢","颗","个","算 赢",
                    "相连","就 赢","乘","乘以","改 成","换 成","设置 为","每 边","格","一","零"]
        phrases += [f"{v} 乘 {v}" for v in numbers] + [f"{v} 子 连胜" for v in numbers]
        # 在边长后显式接连子数，减少相邻的两个数字被合并或漏听。
        phrases += [f"{v} 乘 {v} {v} 子 连胜" for v in numbers]
        phrases += ["十五 乘 十五 五 子 连胜", "四 乘 四 三 个 连 起来 就 赢"]
        self.grammar = json.dumps(phrases + numbers + [c+"色" for c in COLORS] + list(COLORS),ensure_ascii=False)

    def KaldiRecognizer(self, model, rate):
        return self.vosk.KaldiRecognizer(model,rate,self.grammar)


@lru_cache(maxsize=1)
def local_hearing():
    # 与现有桌面共用本机的中文模型和 Vosk 依赖，不安装系统包。
    root = Path(__file__).resolve().parents[2] / "jarvis"
    site = root / ".venv/Lib/site-packages"
    if site.is_dir() and str(site) not in sys.path:
        sys.path.append(str(site))
    # 音乐模块可能已先导入 audio，显式传入 Vosk 以免沿用首次导入时的空值。
    import vosk
    from .audio.asr import VoskASR
    devices = load_hearing({
        "JARVIS_ASR": "off", "JARVIS_TTS": "off",
        **VAD_OPTIONS,
    })
    # Windows Vosk 无法在本机打开含中文的绝对路径。P0 / P3 均从工程目录启动。
    model = root / "models/vosk-model-small-cn-0.22"
    return Hearing(devices.recorder, VoskASR(os.path.relpath(model), _ColorVocabulary(vosk)))


def listen_choice(cancel, hearing=None):
    try:
        raw = (hearing or local_hearing()).recognize(None, cancel)
    except (AudioUnavailable, OSError, ImportError):
        raise ValueError("本地语音不可用，请检查麦克风或手动设置") from None
    check_cancel(cancel)
    spoken = re.sub(r"[\s，。,.！!、]", "", raw)
    try:
        return parse_setup(raw)
    except AmbiguousColors:
        raise
    except ValueError as exc:
        # 只在窗口反馈颜色词，避免展示或记录无关的背景谈话。
        words = re.findall(_COLOR + "色", spoken)
        if words:
            raise ValueError("听到“" + "、".join(words[:10]) + "”。" + str(exc)) from None
        raise
