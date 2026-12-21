"""本地模型调度琴键任务的纯模拟入口。"""

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from .agent import MAX_INPUT, ProviderError, tool_arguments, validate_tool_calls
from .audio.process import run_text_process
from .hearing import AudioUnavailable
from .robot import check_cancel
from .tools import Tool, object_schema


KEYS = tuple(range(1, 8))
MAX_PHRASE = 7
MAX_PRESSES = 12
MAX_TOOL_CALLS = 10
PIANO = Path(__file__).resolve().parents[2] / "期末作业-弹钢琴"
LISTEN_REQUEST = re.compile(r"听(?:听|取|一下|完)?(?:我(?:刚才?|先)?弹|我的(?:琴声|录音))")
NOTE_SELECTION = re.compile(
    r"只(?:把|弹奏?|播放|复弹|取)?(?P<side>最前(?:面)?|前面?|开头|头|最后|后面?|末尾)"
    r"的?(?P<count>[1-7一二两三四五六七])个?音"
)
REVERSE_PLAY = re.compile(r"[\s，,]*(?:倒(?:序|过来|着)|反(?:序|过来|着)|逆序)(?:弹|演奏|复弹|播放)")
WHOLE_PHRASE = re.compile(r"整段|整首|完整|全(?:都|部)|其[余餘]|其他.{0,4}(?:照弹|按原|也弹|照旧)")
SELECTION_COUNTS = dict(zip("一二两三四五六七", (1, 2, 2, 3, 4, 5, 6, 7)))
FIRST_NOTE_RETRY = re.compile(
    r"第(?:一|1)个(?:音|键)?[，,\s]*(?:没(?:有)?(?:响|发声)|未发声)[，,\s]*"
    r"(?:就|则)?(?:把它|再)?补(?:按|弹)?(?:一次|1次)"
)

def play_tool(keys=KEYS, maximum=MAX_PHRASE, description="按顺序模拟按键并逐个回报发声。"):
    return Tool("play_keys", description, object_schema({
        "notes": {
            "type": "array", "items": {"type": "integer", "enum": list(keys)},
            "minItems": 1, "maxItems": maximum,
        },
    }))


PIANO_TOOLS = (Tool("listen_notes", "读取本轮输入的模拟琴声，notes 按听到的顺序排列。",
                   object_schema({})), play_tool())

SYSTEM_PROMPT = (
    "你在纯模拟钢琴上按用户的要求完成任务。使用当前提供的工具。"
    "listen_notes 只读取用户提供的输入旋律。用户要求复弹这段旋律时先用它；"
    "如果没有提供这个工具，说明需要输入音序或 WAV。"
    "弹奏后的听音结论只从 play_keys 的结果读取。"
    "例如用户说先弹 6 号键、没响就补按，第一步是调用 play_keys(notes=[6])。"
    "listen_notes 如果返回 selection，notes 已截取为用户指定的部分，直接基于这些音继续。"
    "selection 中 order 为 reverse 时，必须把 notes 的顺序反转后再调用 play_keys。"
    "用户说只弹指定的一部分时，先取出这一部分，放弃其他音，再按要求排序。"
    "例如听到 [7, 4, 3, 2]，只把开头两个音倒过来弹，实际演奏 [4, 7]。"
    "如果要求弹整段，只调整指定位置，其余音原样保留。"
    "每一轮最多调用一个工具，收到结果后再决定下一步。"
    "如果下一步取决于某个键的发声情况，先仅按这个键并查看该次结果。"
    "listen_notes 返回 first_press_before_feedback 时，第一批 play_keys 的 notes 就用这个数组。"
    "play_keys 返回 retry_required 时，下一次只补按这个键并等待发声结果。"
    "remaining_notes 是补按完成后还要弹的原音序。"
    "不要重新弹已经确认的部分；继续处理 remaining_notes，空数组表示片段完成。"
    "status 为 sounded 表示模拟发声，miss 表示明确未发声，uncertain 表示听音无法确认。"
    "uncertain 时暂停本轮，告知用户需要复核，结束工具调用。按用户明确指定的条件处理，"
    "没有用户要求就不要自动补弹。若工具报错，按当时记录说明还完成了什么。"
    "若目标或操作顺序不明确，暂停并询问。最后简要报告结果，明确它是模拟结果。"
)


def heard_selection(text, heard):
    match = NOTE_SELECTION.search(text)
    if not match or WHOLE_PHRASE.search(text):
        return {"notes": list(heard)}
    count_text = match["count"]
    count = int(count_text) if count_text.isascii() else SELECTION_COUNTS[count_text]
    if len(heard) < count:
        raise ProviderError(f"本轮只听到 {len(heard)} 个音，无法截取 {count} 个音。")
    tail = match["side"] in ("最后", "后", "后面", "末尾")
    selected = heard[-count:] if tail else heard[:count]
    selection = {"side": "last" if tail else "first", "count": count}
    if REVERSE_PLAY.match(text, match.end()):
        selection["order"] = "reverse"
    return {"notes": list(selected), "selection": selection}


def run(provider, text, heard=(), miss_first=None, *, uncertain_first=None, cancel=None, on_step=None, balls=()):
    """模型选择技能和参数，返回独立于模型描述的模拟实绩。"""
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_INPUT:
        raise ValueError(f"请输入 1–{MAX_INPUT} 个字符。")
    if len(heard) > MAX_PHRASE or any(type(key) is not int or key not in KEYS for key in heard):
        raise ValueError("输入音序应为最多七个 1–7 的整数键号。")
    if miss_first is not None and (type(miss_first) is not int or miss_first not in KEYS):
        raise ValueError("模拟漏音键必须在 1–7 之间。")
    if uncertain_first is not None and (type(uncertain_first) is not int or uncertain_first not in KEYS):
        raise ValueError("模拟听音不确定的键必须在 1–7 之间。")
    if miss_first is not None and uncertain_first is not None:
        raise ValueError("每轮请选择一种首按模拟反馈。")

    cancel = cancel if cancel is not None else Event()
    listen_required = LISTEN_REQUEST.search(text) is not None
    listen_instruction = ""
    if listen_required:
        listen_instruction = ("本轮必须先调用 listen_notes，再按读到的键号演奏。" if heard
                              else "本轮缺少用户要求听取的音序，请请求补充输入。")
    messages = [{"role": "system", "content": SYSTEM_PROMPT + listen_instruction},
                {"role": "user", "content": text.strip()}]
    definitions = [tool.function() for tool in PIANO_TOOLS if heard or tool.name != "listen_notes"]
    if balls:
        if len(balls) > 12 or any(c not in ("红", "绿", "蓝") for c in balls):
            raise ValueError("彩球识别结果无效。")
        messages[0]["content"] += (
            "已选择彩球图片。先用 list_balls 获取从左到右的颜色。只问颜色或数量时只回答，不弹琴。"
            "按用户映射演奏，未指定映射时红绿蓝分别对应1、3、5。每批最多7键，总共最多12键。"
        )
        definitions.append(Tool("list_balls", "读取本地图片中从左到右的球色。", object_schema({})).function())
    observed = False
    report = {"mode": "mock", "model": provider.name, "trace": [], "presses": []}
    seen_keys = set()
    listened = False
    expected_play = None
    first_note_retry = FIRST_NOTE_RETRY.search(text) is not None
    retry_key = None
    rechecked_at = -1

    try:
        for _ in range(MAX_TOOL_CALLS * 2 + 2):
            check_cancel(cancel)
            pending = None if expected_play is None else expected_play
            if retry_key is not None:
                pending = [retry_key]
            elif pending and first_note_retry and not report["presses"]:
                pending = pending[:1]
            available = definitions
            if retry_key is not None and "pause" not in report:
                available = [play_tool((retry_key,), 1, f"先单独补按 {retry_key} 号键。").function()]
            if getattr(provider, "cancellable_requests", False):
                response = provider.complete(messages, available, cancel=cancel)
            else:
                response = provider.complete(messages, available)
            check_cancel(cancel)
            if not isinstance(response, dict):
                raise ProviderError("模型响应格式错误。")
            calls = response.get("tool_calls")
            if calls is None or calls == []:
                reply = response.get("content")
                if not isinstance(reply, str) or not reply.strip():
                    raise ProviderError("模型未给出有效回复。")
                if balls and not observed:
                    raise ProviderError("模型尚未读取彩球识别结果。")
                if listen_required and heard and not listened:
                    raise ProviderError("本轮尚未读取用户提供的音序。")
                if "pause" not in report and pending:
                    if rechecked_at == len(report["presses"]):
                        raise ProviderError("指定片段或补按尚未完成。")
                    rechecked_at = len(report["presses"])
                    report["completion_recheck"] = pending
                    messages.extend([
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": (
                            f"程序核对实际按键后发现任务未完成。继续执行原请求，"
                            f"先调用 play_keys，参数 notes 为 {pending}，再核对结果。"
                        )},
                    ])
                    continue
                report["model_reply"] = reply.strip()
                break
            validate_tool_calls(calls)
            if "pause" in report:
                report["pause"]["blocked_tools"] = [call["function"]["name"] for call in calls]
                raise ProviderError("听音无法确认，本轮后续工具调用已暂停。")
            if len(calls) != 1:
                raise ProviderError("这一轮需要先读到前一步反馈，未执行并列调用。")
            if len(report["trace"]) >= MAX_TOOL_CALLS:
                raise ProviderError("已达到本轮工具调用上限。")

            call = calls[0]
            function = call["function"]
            name = function["name"]
            arguments = tool_arguments(function)
            if retry_key is not None and name != "play_keys":
                result = {"error": f"本次没有按键。请先单独补按 {retry_key} 号键。",
                          "expected_notes": [retry_key]}
            elif name == "list_balls" and balls and arguments == {}:
                result = {"left_to_right": list(balls)}
                observed = True
            elif name == "listen_notes" and arguments == {}:
                if not heard:
                    raise ProviderError("没有提供模拟输入音序，请先准备音序。")
                result = heard_selection(text, heard)
                listened = True
                if not report["presses"] and result.get("selection", {}).get("order") == "reverse":
                    expected_play = result["notes"][::-1]
                    if first_note_retry:
                        result["first_press_before_feedback"] = expected_play[:1]
            elif name == "play_keys" and isinstance(arguments, dict) and arguments.keys() == {"notes"}:
                notes = arguments["notes"]
                if not isinstance(notes, list) or not 1 <= len(notes) <= MAX_PHRASE or any(
                    type(key) is not int or key not in KEYS for key in notes
                ):
                    raise ProviderError("无效音序，需要 1–7 个整数键号，每个键号在 1–7 之间。")
                if len(report["presses"]) + len(notes) > MAX_PRESSES:
                    raise ProviderError("这次调用会超过本轮按键总数上限。")
                if balls and not observed:
                    raise ProviderError("未读取球色，已阻止模拟演奏。")
                if listen_required and not listened:
                    result = {"error": "本次没有按键。先调用 listen_notes 取得用户的输入音序。"}
                elif pending is not None and notes != pending[:len(notes)]:
                    message = (f"本次没有按键。请先单独补按 {retry_key} 号键。" if retry_key is not None
                               else "本次没有按键。先按 expected_notes，再根据发声结果继续。")
                    result = {"error": message, "expected_notes": pending}
                else:
                    pressed = []
                    for key in notes:
                        status = "sounded"
                        if key not in seen_keys:
                            if key == uncertain_first:
                                status = "uncertain"
                            elif key == miss_first:
                                status = "miss"
                        pressed.append({"key": key, "status": status})
                        seen_keys.add(key)
                        if status == "uncertain":
                            report["pause"] = {"reason": "uncertain_feedback", "key": key}
                            break
                    retried_key = retry_key
                    if expected_play is not None:
                        if retried_key is None:
                            expected_play = expected_play[len(pressed):]
                            if first_note_retry and not report["presses"] and pressed[0]["status"] == "miss":
                                retry_key = pressed[0]["key"]
                        else:
                            retry_key = None
                        if not expected_play and retry_key is None:
                            expected_play = None
                    report["presses"].extend(pressed)
                    result = {"presses": pressed}
                    if "pause" in report:
                        result.update(paused=True, skipped_notes=notes[len(pressed):])
                    elif pending is not None:
                        result["remaining_notes"] = expected_play or []
                    if retry_key is not None:
                        result["retry_required"] = retry_key
                    if retried_key is not None:
                        result["retried_key"] = retried_key
            else:
                raise ProviderError("工具或参数不在允许范围内。")

            step = {"tool": name, "arguments": arguments, "result": result}
            report["trace"].append(step)
            if on_step is not None:
                on_step(step)
            messages.extend([
                {"role": "assistant", "content": response.get("content"), "tool_calls": calls},
                {"role": "tool", "tool_call_id": call["id"],
                 "content": json.dumps(result, ensure_ascii=False)},
            ])
        else:
            raise ProviderError("已达到本轮调度上限。")
    except ProviderError as error:
        report["error"] = str(error)

    return report


def wav_notes(wav, profile, *, cancel=None):
    """通过课程程序的 JSON 事件接口读取离线音符。"""
    analyzer = PIANO / "audio_notes.py"
    if not analyzer.is_file() or not wav.is_file() or not profile.is_file():
        raise ValueError("请确认课程音频程序、WAV 和听音模板都存在。")
    cancel = cancel if cancel is not None else Event()
    with TemporaryDirectory(prefix="jarvis-piano-") as directory:
        events_file = Path(directory) / "events.json"
        try:
            run_text_process([
                sys.executable, "-B", "-X", "utf8", str(analyzer), "--wav", str(wav.resolve()),
                "--profile", str(profile.resolve()), "--save-events", str(events_file),
            ], "", cancel, 20, "WAV 听音")
            events = json.loads(events_file.read_text(encoding="utf-8"))["events"]
        except (AudioUnavailable, OSError, ValueError, KeyError) as error:
            raise ValueError("课程音频程序未能分析该 WAV，请检查音频格式、模板及 NumPy。") from error
    keys = [event.get("key") for event in events]
    key_names = tuple(map(str, KEYS))
    if not 1 <= len(keys) <= MAX_PHRASE or any(key not in key_names for key in keys):
        raise ValueError("WAV 需要包含一到七个已确认的单音。")
    return tuple(map(int, keys))


def main():
    from .local_model import LocalProvider

    parser = argparse.ArgumentParser(description="让本地 Qwen 调度纯模拟琴键。")
    parser.add_argument("--text", required=True, help="自然语言任务")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--heard", nargs="+", type=int, choices=KEYS, default=(),
                        help="模拟听到的键号")
    source.add_argument("--wav", type=Path, help="用课程音频程序分析离线 WAV")
    parser.add_argument("--profile", type=Path, help="分析 WAV 使用的听音模板")
    feedback = parser.add_mutually_exclusive_group()
    feedback.add_argument("--miss-first", type=int, choices=KEYS, help="模拟指定琴键第一次未发声")
    feedback.add_argument("--uncertain-first", type=int, choices=KEYS, help="模拟指定琴键第一次听音不确定")
    parser.add_argument("--assets", type=Path, help="已有本地 Qwen 和 llama.cpp 的资产目录")
    args = parser.parse_args()
    if args.profile is not None and args.wav is None:
        parser.error("--profile 需要 --wav")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        heard = (wav_notes(args.wav, args.profile or PIANO / "config" / "key_audio_profile.json")
                 if args.wav is not None else args.heard)
        provider = LocalProvider(args.assets)
        try:
            report = run(provider, args.text, heard, args.miss_first, uncertain_first=args.uncertain_first)
            report["input"] = "wav" if args.wav is not None else ("mock_notes" if heard else "none")
        finally:
            provider.close()
    except (ValueError, ProviderError) as error:
        print(error, file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if "error" in report else 0


if __name__ == "__main__":
    raise SystemExit(main())
