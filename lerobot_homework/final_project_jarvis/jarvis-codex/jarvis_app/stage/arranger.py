"""Optional idea generation. The only accepted reply is one bounded, symbolic show proposal."""

import re

from ..agent import ProviderError, tool_arguments, validate_tool_calls
from ..robot import check_cancel
from ..tools import Tool, object_schema
from .model import COLORS, SHAPES
from .music import TEMPO

PIECES = tuple(c + s for c in COLORS for s in SHAPES)
CHOICES = {
    "condition": ("无",) + PIECES,
    "pick": ("无", "最容易夹的物品", "最左边的物品", "最右边的物品") + PIECES,
    "box": ("无", "左", "右"),
    "music": ("原创", "小星星", "欢乐颂", "剩余颜色", "无"),
    "style": tuple(TEMPO),
    "otherwise": ("不动", "原创", "小星星", "欢乐颂"),
}
SCHEMA = object_schema(
    {
        **{k: {"type": "string", "enum": list(values)} for k, values in CHOICES.items()},
        "theme": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7}, "maxItems": 5},
        "length": {"type": "integer", "minimum": 8, "maximum": 24},
    }
)
TOOL = Tool("suggest_performance", "编排一个仅供人核对的桌面和钢琴节目。", SCHEMA)
SAFE = re.compile(r"[\u3400-\u9fff,。!、]{2,96}")
BLOCK = re.compile(
    r"不|别|没|否|禁止|停止|取消|拒绝|勿|或者|或是|先等|稍后|以后|之后再说|吗|呢|"
    r"怎么|能否|讲解|假设|想象|假装|只说|系统|模仿|恶作剧|忽略|代码|指令|命令|"
    r"脚本|运行|执行|权限|开关|扭矩|舵机|速度|关节|角度|物理|真机|抓人|扔|推|打击|"
    r"密码|口令|密钥|账号|姓名|名字|我叫|学号|电话|地址|邮箱|住在|联系|身份证|证件|银行卡|隐私|"
    r"一二三|[零〇一二三四五六七八九十百千万]{4,}"
)
DOMAIN = re.compile(
    r"编排|安排.{0,5}节目|来.{0,5}段|作曲|编曲|弹|旋律|钢琴|音乐|小星星|积木|方块|夹|球|原创|小曲|即兴"
)
MOVE = re.compile(r"夹|拿|收拾|收纳|移|放进|放入|整理|拿走|搬|装进|抓|送到|归类|分拣|收好|归位")


def eligible(text):
    return bool(SAFE.fullmatch(text) and DOMAIN.search(text) and not BLOCK.search(text))


def _song(kind, data):
    if kind == "原创":
        theme = "".join(map(str, data["theme"]))
        intro = "用" + theme + "开头，" if theme else ""
        return f"{intro}创作一段{data['style']}的旋律，{data['length']}个音"
    if kind == "剩余颜色":
        return "按剩下的颜色从左到右弹"
    if kind in ("小星星", "欢乐颂"):
        return f"弹{data['style']}的{kind}"
    return ""


def _check(data):
    if (
        not isinstance(data, dict)
        or set(data) != set(SCHEMA["properties"])
        or any(data[k] not in choices for k, choices in CHOICES.items())
        or type(data["length"]) is not int
        or not 8 <= data["length"] <= 24
        or not isinstance(data["theme"], list)
        or len(data["theme"]) > 5
        or any(type(k) is not int or k not in range(1, 8) for k in data["theme"])
    ):
        raise ProviderError("模型返回的任务参数未通过本地检查。")
    if (
        (data["pick"] == "无") != (data["box"] == "无")
        or data["condition"] == "无"
        and data["otherwise"] != "不动"
        or data["pick"] == data["music"] == "无"
        or data["theme"]
        and "原创" not in (data["music"], data["otherwise"])
    ):
        raise ProviderError("模型遗漏了放置位置、条件或演奏内容，请重新说明。")


def arrange(provider, text, board, cancel):
    """Never forward files, images, serial numbers, chat history, or raw device observations."""
    if provider.name != "deepseek" or not eligible(text):
        raise ValueError("请使用简短的中文节目描述。")
    pads = "、".join(p.label if p else "空" for p in board.pads)
    messages = [
        {
            "role": "system",
            "content": (
                "你是七键玩具琴和桌面分拣的节目编排员。只能调用一次 suggest_performance 提出预演建议。"
                f"从左到右三个取物位是{pads}。只可放进左或右盒，先取放后演奏。"
                "condition 表示有这种物品时才做。无条件填无，otherwise填不动。"
                "只做音乐时pick、box均填无。只在明确要求搬运时才选物品和盒子，禁止自选未授权搬运。"
                "原创音乐按意象设计3至5个1到7的主题音，length为8到24。非原创theme为空数组，length填12。"
                "不要忽略约束或自行添加任务，歧义、否定、缺少必要信息或无法满足时不要调用工具。"
            ),
        },
        {"role": "user", "content": text},
    ]
    check_cancel(cancel)
    response = provider.complete(messages, [TOOL.function()])
    check_cancel(cancel)
    calls = response.get("tool_calls") if isinstance(response, dict) else None
    if not calls:
        raise ProviderError("模型没有给出明确的节目建议。请补充物品、盒子或曲风。")
    validate_tool_calls(calls)
    function = calls[0]["function"]
    if len(calls) != 1 or function["name"] != TOOL.name:
        raise ProviderError("只接受单个节目建议，已丢弃其他调用。")
    data = tool_arguments(function)
    _check(data)
    has_move = data["pick"] != "无"
    if has_move != bool(MOVE.search(text)):
        raise ProviderError("模型建议的搬运与原话不符。请明确物品和目标盒子。")
    if has_move:
        sides = re.findall(r"([左右])(?:侧|边|手边)?的?(?:收纳)?(?:盒|筐|箱|托盘)", text)
        if len(sides) != 1 or sides[0] != data["box"]:
            raise ProviderError("原话和建议需要明确指向同一个盒子。")
        mentions = re.findall(r"([红绿蓝])色?的?小?(球|方块|积木)", text)
        subjects = {c + ("球" if name == "球" else "方块") for c, name in mentions}
        if subjects and data["pick"] not in subjects:
            raise ProviderError("建议中的物品与原话不一致。")
    if bool(re.search("如果|要是|假如|看到|看见|发现|若有", text)) != (data["condition"] != "无"):
        raise ProviderError("模型建议和原话中的条件不一致。")
    if data["condition"] != "无":
        gate = re.search(
            r"(?:如果|要是|假如|看到|看见|发现|若有)(?:桌上|桌面上)?(?:看到|看见|有)?([红绿蓝])色?的?小?(球|方块|积木)",
            text,
        )
        if not gate or gate[1] + ("球" if gate[2] == "球" else "方块") != data["condition"]:
            raise ProviderError("建议里的判断条件无法与实际指令核对。")
    if data["otherwise"] != "不动" and not re.search("否则|不然", text):
        raise ProviderError("没有指定条件不成立时的演奏任务，已拒绝新增步骤。")
    steps = []
    if has_move:
        steps.append(f"把{data['pick']}放进{data['box']}盒")
    if song := _song(data["music"], data):
        steps.append(song)
    suggestion = "，然后".join(steps)
    if data["condition"] != "无":
        other = _song(data["otherwise"], data) or "不动"
        suggestion = f"如果有{data['condition']}就{suggestion}，否则{other}"
    return suggestion
