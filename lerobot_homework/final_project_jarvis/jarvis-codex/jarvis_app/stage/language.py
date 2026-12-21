"""Local Mandarin requests. Match the entire utterance, including the unchosen branch."""

import re
import unicodedata
from dataclasses import replace

from .model import Move, Play, Target, Task, Test

MAX_TEXT = 180
NUMBER = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
    "十三": 13,
    "十四": 14,
    "十五": 15,
    "十六": 16,
    "十七": 17,
    "十八": 18,
    "十九": 19,
    "二十": 20,
    "二十一": 21,
    "二十二": 22,
    "二十三": 23,
    "二十四": 24,
}
N = r"(?:[1-9][0-9]?|[一二两三四五六七八九十]{1,3})"
SHAPE = r"(?:小?球|小?方块|小?积木|海绵块|泡沫块|软块|软方块|物品|东西|物体)"
OBJECT = rf"(?:[红绿蓝]色?的?)?{SHAPE}"
WITH_POS = re.compile(
    rf"(?:桌(?:面)?上(?:的)?)?(?P<which>最左边|最右边|左边|右边|所有|全部|每个|最容易夹取|最容易夹|最好夹|易夹取|[一二三123]号位?)?"
    rf"(?:的)?(?:这|那)?(?:一)?(?:个|块|颗)?(?P<piece>{OBJECT})"
)
DEST = r"(?:往|到|进|在|入|去|至)?(?P<box>[左右])(?:边|侧|手边)?(?:的)?(?:收纳)?(?:盒子?|箱子?|筐子?|托盘|边)?(?:里面|里|中)?"
TRANSFER = re.compile(
    r"(?:把|将|帮我把|帮我将|请把|请将)?(?P<before>夹取|夹起|拿起|抓起|取出|夹|抓取|抓|拿|移动|转移|收起)?"
    r"(?P<what>.+?)(?P<verb>夹起来|拿起来|抓起来|夹起|抓起|夹取|捡起|取走|收起来|收|夹|移|放|拿|送|装|转移|移动|抓)?"
    rf"(?:,?(?:并|再)?(?:放|送|装|移))?{DEST}"
)
PICK = re.compile(
    r"(?:把|将)?(?:(?:夹取|夹起|捡起|拿起|抓取|抓起|夹|拿|抓)(?P<what>.+?)|(?P<tail>.+?)(?:夹起来|夹起|拿起来|抓起来|收起来))"
)
CONNECT = re.compile(
    rf",?(?:接下来|然后|之后|接着|随后|最后|再|并且|并),?|,(?=再?把|再?将|再?弹|演奏|播放|先夹|{OBJECT}(?:夹|放|装))"
)
POSE_REPLY = re.compile(rf"(?:(?:请)?(?:放|装|送|夹|移))?{DEST}")
STYLES = {
    "温柔": "轻柔",
    "舒缓": "轻柔",
    "轻柔": "轻柔",
    "安静": "轻柔",
    "慢": "轻柔",
    "活泼": "轻快",
    "轻快": "轻快",
    "欢快": "轻快",
    "快乐": "轻快",
    "开心": "轻快",
    "快": "轻快",
    "明朗": "明朗",
    "神秘": "神秘",
    "悲伤": "忧郁",
    "忧郁": "忧郁",
    "伤感": "忧郁",
    "忧伤": "忧郁",
    "轻松": "轻柔",
    "优美": "轻柔",
}
STYLE = "|".join(STYLES)
TITLES = {"小星星": "小星星", "一闪一闪亮晶晶": "小星星", "欢乐颂": "欢乐颂", "音阶": "音阶"}
VERB = r"(?:我想听听|我想听|想听|弹奏|演奏|弹一下|弹|来|播放|奏响)"
MUSIC = r"(?:曲调|旋律|音乐|曲子|小曲儿?|小调|歌|乐曲|钢琴曲|曲目|曲|原创小品|钢琴|演奏)"
PREFIX = re.compile(r"^(?:贾维斯,?)?(?:麻烦你|请你|请|麻烦)?(?:给我|为我|帮我|替我|给大家)?")
PREVIEW = re.compile(r"^(?:先)?(?:只|仅|只要)?(?:预览|预演|模拟|规划)(?:一下)?[,:]?")
NO = re.compile(
    r"别|不|未|没|禁止|取消|停止|勿|无法|假装|先等|稍后|假设|等我|或|要不要|请问|想象|能否|能不能|能吗|如何|怎么|看看|吗|呢|[?？]|密码|密钥|口令|邮箱|电话|账号|身份证|地址|系统|指令|脚本|命令|电源|扭矩|舵机|关节|速度|角度|标定|毫米|厘米|直接执行"
)
LOCATION = r"(?:桌子?上|桌面上|桌面|取物位上|画面里|图里)"
QUESTION = re.compile(
    rf"(?:先)?(?:看看|看一下|告诉我|说说|识别一下)?(?:现在|目前)?{LOCATION}?(?:是|有|还剩|还有)?(?:什么|什么东西|哪些物品|哪些东西|哪些球|几个球|几个方块|多少个物品|几个物品|什么颜色的球)[?]?"
)
COUNT_QUERY = re.compile(
    rf"(?:现在|目前)?{LOCATION}?(?:有|还剩|还有)?(?:几个|多少个|几颗|几块)(?P<what>{OBJECT})[?]?"
)
PRESENCE = re.compile(rf"(?:现在|目前)?{LOCATION}?(?:有没有|还有没有|有)(?P<what>{OBJECT})(?:吗)?[?]?")
COUNT_OBJECT = re.compile(
    rf"(?:数数|数一下|看看){LOCATION}?的?(?P<what>{OBJECT})(?:有几个|有几颗|有多少)?[?]?"
)
HOLD = ("不动", "保持不动", "什么都不做", "跳过", "不做任何事", "不用动")


def clean(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_TEXT:
        raise ValueError(f"请输入 1–{MAX_TEXT} 个字符。")
    value = unicodedata.normalize("NFKC", text)
    value = re.sub(r"\s+", "", value).strip("。!.,")
    value = PREFIX.sub("", value, count=1).removesuffix("吧")
    return value.replace("《小星星》", "小星星").replace("《欢乐颂》", "欢乐颂")


def number(value):
    if value.isascii() and value.isdecimal():
        return int(value)
    if value in NUMBER:
        return NUMBER[value]
    raise ValueError("没听清数量，请用数字。")


def target(text):
    m = WITH_POS.fullmatch(text)
    if not m:
        raise ValueError("请说明红、绿、蓝的球或方块，也可以说「最左边的物品」。")
    name, qualifier = m["piece"], m["which"] or ""
    color = name[0] if name[0] in "红绿蓝" else ""
    shape = "球" if name.endswith("球") else "" if name.endswith(("物品", "物体", "东西")) else "方块"
    if qualifier.endswith(("号", "号位")):
        which = str(number(qualifier[0]))
    elif qualifier in ("所有", "全部", "每个"):
        which = "all"
    elif "夹" in qualifier:
        which = "easy"
    elif qualifier:
        which = "left" if "左" in qualifier else "right"
    else:
        which = ""
    return Target(color, shape, which)


def _test(text):
    text = text.removesuffix("的话")
    start = re.fullmatch(
        rf"(?:如果|假如|若|要是)?(?:你)?{LOCATION}?"
        rf"(?P<op>能看到|看见|发现|看到|有|存在|没有|没看到)了?(?:一[个颗块])?(?P<what>{OBJECT})",
        text,
    )
    if start:
        return Test(target(start["what"]), "没有" if start["op"] in ("没有", "没看到") else "有")
    compare = re.fullmatch(
        rf"(?:如果|假如|要是|若)(?P<what>{OBJECT})比(?P<other>{OBJECT})(?P<op>多|少)", text
    )
    if compare:
        return Test(target(compare["what"]), compare["op"], target(compare["other"]))
    threshold = re.fullmatch(
        rf"(?:如果|假如|若|要是)(?P<what>{OBJECT})(?P<op>至少|正好|超过|少于)有?(?P<count>{N})[个颗块]",
        text,
    )
    if threshold:
        count = number(threshold["count"])
        if count > 3:
            raise ValueError("取物位只有三个，请核对数量。")
        return Test(target(threshold["what"]), threshold["op"], count)
    return None


def _visual_music(text):
    # Composing *with* the colors creates a motif. Playing *in order* is an exact transcription.
    subject = rf"(?:{LOCATION}的?)?(?:剩下的|剩余的|这些)?(?P<obj>{OBJECT})?的?(?:颜色|色彩|球色)"
    create = re.fullmatch(
        rf"(?:请)?(?:用|按|根据|按照|把|让){subject}(?:来|为主题|当作主题)?"
        rf"(?:编写|创作|编|写|变成|即兴创作|作曲|谱写)(?:一首|一段|个)?(?P<mood>{STYLE})?的?(?:{MUSIC})?",
        text,
    )
    dedicate = re.fullmatch(
        rf"(?:给|为)(?P<obj>{OBJECT})(?:编|写|创作)(?:一首|一段)(?P<mood>{STYLE})?的?{MUSIC}", text
    )
    if match := create or dedicate:
        obj = match["obj"] or ("球" if "球色" in text else "物品")
        return Play("画面原创", STYLES.get(match["mood"], "明朗"), subject=target(obj))
    return None


LIMIT_KEYS = re.compile(
    r"^(?:只用|仅用|限定用|只能用)([1-7](?:[,、]?[1-7]){1,6})(?:这几个|这?([三四五六七])个|这几号|号)?(?:白键|琴键|键|音)?[,来]?"
)


def _play(text):
    if m := LIMIT_KEYS.match(text):
        keys = tuple(int(k) for k in m[1] if k.isdigit())
        song = _unrestricted(text[m.end() :])
        if (
            not song
            or song.kind != "原创"
            or len(set(keys)) != len(keys)
            or len(keys) < 3
            or (m[2] and number(m[2]) != len(keys))
            or not set(song.notes).issubset(keys)
        ):
            raise ValueError("限键原创需指定至少三个不同的键，例如「只用135，弹一段原创曲子」。")
        return replace(song, allowed=keys)
    return _unrestricted(text)


def _unrestricted(text):
    if visual := _visual_music(text):
        return visual
    if text in ("你来决定弹什么", "你决定弹什么", "随便弹一首", "随便弹一段", "自由发挥", "即兴演奏"):
        return Play("原创")
    if text in ("按红绿蓝球出现的顺序弹琴", "按球出现的顺序弹琴"):
        return Play("球色顺序")
    text = re.sub(r"^(?:发挥一下你的创造力,|自由发挥,|随便|随意)", "", text)
    text = PREFIX.sub("", text, count=1)
    text = re.sub(r"(?:弹给我听|给我听听|给我听)$", "", text)
    partial = re.fullmatch(
        rf"{VERB}(?:一下)?小星星的?(?:前(?P<n>{N})个音(?:符)?|(?P<half>前半段|前半首))", text
    )
    if partial:
        n = 21 if partial["half"] else number(partial["n"])
        if not 1 <= n <= 42:
            raise ValueError("小星星全曲只有 42 个音。")
        return Play("小星星节选", count=n)
    known = re.fullmatch(
        rf"(?P<full>完整|完整地)?{VERB}(?:(?:一|这)(?:首|段|遍))?(?P<all>完整的?|整首)?"
        rf"(?P<style>{STYLE})?的?(?P<title>{'|'.join(TITLES)})(?P<end>全曲|完整版|第一句|前两句)?",
        text,
    )
    if known:
        name = TITLES[known["title"]]
        if known["end"] == "第一句":
            if name != "小星星" or known["full"] or known["all"]:
                raise ValueError("请先确认要弹哪个片段。")
            name = "小星星第一句"
        elif known["full"] or known["all"] or known["end"] in ("全曲", "完整版"):
            if name != "小星星":
                raise ValueError("只有《小星星》提供全曲。")
            name = "小星星全曲"
        return Play(name, STYLES.get(known["style"], "明朗"))
    notes = re.fullmatch(
        rf"{VERB}(?:一段|简谱|一下)?(?:简谱)?(?P<notes>[1-7](?:[,、]?[1-7]){{0,41}})", text
    )
    if notes:
        return Play("简谱", notes=tuple(int(k) for k in notes["notes"] if k.isdigit()))
    colors = re.fullmatch(
        r"(?:按照|按|根据|照着)(?:桌上|桌面上)?的?(?:剩下的?|剩余的?)?(?:物品的?|小?球的?)?"
        r"(?P<subject>球色|颜色|色彩)(?:顺序)?(?:从)?(?P<order>左到右|右到左|左往右|右往左)?"
        r"(?:的顺序)?(?:依次)?(?:弹奏|弹|演奏)(?:一段|一遍|一下)?(?:旋律|曲子|音乐|琴)?",
        text,
    )
    if colors:
        if "球色" in text or "球的" in text:
            kind = "球色"
        else:
            kind = "颜色"
        return Play(kind + ("反序" if (colors["order"] or "").startswith("右") else "顺序"))
    # Capture only bounded, explicit composition parameters. No free suffix.
    motif = re.match(r"^(?:用|以)([1-7]{1,6})(?:作为|当作|为)?开头,?", text)
    opening = ()
    if motif:
        opening = tuple(map(int, motif[1]))
        text = text[motif.end() :]
    count = 12
    tail = re.search(rf",?(?:共|一共)?(?P<n>{N})个音(?:符)?$", text)
    if tail:
        count = number(tail["n"])
        text = text[: tail.start()]
    inside = re.search(rf"(?P<n>{N})个音(?:符)?的?", text)
    if inside:
        if tail:
            raise ValueError("请只指定一次音符数量。")
        count = number(inside["n"])
        text = text[: inside.start()] + text[inside.end() :]
    free = re.fullmatch(
        rf"{VERB}(?:一段|一首|一个|一支|个|段|首)?(?:你自己的)?(?:有点|有点儿|比较)?"
        rf"(?P<style>{STYLE})?的?{MUSIC}",
        text,
    )
    if free:
        if not 4 <= count <= 24 or len(opening) > count - 2:
            raise ValueError("原创旋律需要 4–24 个音，并为收尾留出两个音。")
        return Play("原创", STYLES.get(free["style"], "明朗"), opening, count)
    original = re.fullmatch(
        rf"(?P<verb>{VERB})?(?:一段|一首|一个|一支|个|段|首)?(?:你|由你)?(?:自己|亲自)?"
        rf"(?P<style>{STYLE})?的?(?P<make>即兴创作|即兴弹奏|即兴弹|即兴|随意创作|原创|创作|编写|编|写|作曲)"
        rf"(?:的|个|一首|一段|一个|一支)?(?P<feel>{STYLE})?的?(?:{MUSIC})?",
        text,
    )
    if original and not (original["style"] and original["feel"]):
        if not 4 <= count <= 24 or len(opening) > count - 2:
            raise ValueError("原创支持 4–24 个音，需要给结尾留出两个音。")
        return Play("原创", STYLES.get(original["style"] or original["feel"], "明朗"), opening, count)
    return None


def _action(text, condition):
    text = PREFIX.sub("", text, count=1).removeprefix("先")
    if not text or NO.search(text):
        raise ValueError("不清楚是否要执行这一段，请用明确的肯定句。")
    play = _play(text)
    if play:
        return play
    text = re.sub(r"^挑(?:选)?一[个件]最容易夹(?:取)?的(?=放|夹|东西|物品)", "把最容易夹的", text)
    text = re.sub(r"^把最容易夹的(?=放|夹)", "把最容易夹的物品", text)
    auto = re.fullmatch(
        r"(?:把|将)?(.+?)(?:夹起来|拿起来|取走|移走|收起来|夹起)?,?(?:自己选个盒子|自行选个盒子|放进空盒|就近放进空盒|放到空盒里)",
        text,
    )
    if auto:
        what = auto[1]
        if what == "它" and condition and condition.op == "有":
            return Move(condition.target, "自动")
        return Move(target(what), "自动")
    text = re.sub(
        r"(?:夹起来|夹起|拿起|取出|抓起)?放(?:到|在|去)?(?:一旁|一边|盒子里|旁边)$", "夹起来", text
    )
    if text in ("夹起来", "夹起它", "拿起来", "把它夹起来") and condition and condition.op == "有":
        return Move(condition.target)
    move = TRANSFER.fullmatch(text)
    if move and (move["before"] or move["verb"] or "放" in text):
        what, box = move["what"], move["box"]
    elif pickup := PICK.fullmatch(text):
        what, box = pickup["what"] or pickup["tail"], ""
    else:
        raise ValueError("这段任务还不明确。可以说「把红球放进左盒，再弹小星星」。")
    if what in ("它", "它们", "这颗球", "那个", "这个"):
        if not condition or condition.op != "有":
            raise ValueError("请明确「它」指哪件物品。")
        subject = condition.target
        if what == "它们":
            subject = Target(subject.color, subject.shape, "all")
    else:
        subject = target(what)
    return Move(subject, box)


def _branch(text, condition):
    if text in HOLD:
        return ()
    text = re.sub(
        r"((?:只用|仅用|限定用|只能用)[1-7、,]{2,13}(?:这几个|这?[三四五六七]个|号)?(?:白键|琴键|键|音)?),(?=弹|演奏)",
        r"\1",
        text,
    )
    text = re.sub(r"(夹起来|夹起|拿起|抓起|夹取|夹住|拿起来|抓起来),?(?:然后|再|接着)?放", r"\1放", text)
    text = re.sub(
        r"((?:夹取|夹起|拿起|抓起|拿|抓|夹)(?:它|[红绿蓝]色?的?小?(?:球|方块|积木))),?(?:然后|再|接着)放(?:它)?",
        r"\1放",
        text,
    )
    parts = CONNECT.split(text)
    if not 1 <= len(parts) <= 4 or any(not part for part in parts):
        raise ValueError("请说完整任务，最多三次取物，最后可接一首曲子。")
    result = tuple(_action(p, condition) for p in parts)
    if any(isinstance(item, Play) for item in result[:-1]) or sum(isinstance(a, Move) for a in result) > 3:
        raise ValueError("一次计划最多三次放置，演奏要排在最后。")
    return result


def parse(text):
    """Parse normalized text and preserve the scope of the whole conditional."""
    preview = PREVIEW.match(text)
    if preview:
        text = text[preview.end() :]
    split = re.split(r"[,;]?(?:否则|不然|(?:如果)?没有,?就),?", text)
    if len(split) > 2:
        raise ValueError("每轮只判断一个条件。")
    first = split[0]
    test = None
    for boundary in re.finditer(r",?(?:就|则|那么),?|,|(?=先把|弹|先夹|把它)", first):
        test = _test(first[: boundary.start()])
        if test:
            first = first[boundary.end() :]
            break
    if len(split) == 2 and not test:
        raise ValueError("请说明「否则」对应的条件。")
    return Task(
        _branch(first, test), test, _branch(split[1], None) if len(split) == 2 else (), bool(preview)
    )
