"""One-window teaching. Only validated intent survives a change of scene."""

import re
from dataclasses import dataclass, replace

from . import language
from .model import Answer, Task

NAME = r"(?P<name>[\u4e00-\u9fff]{2,8})"
TEACH = re.compile(rf"(?:记住|学会|学习)(?:一个)?节目{NAME}[:,](?P<rule>.+)")
CALL = re.compile(rf"(?:再)?(?:表演|演出)(?:一次|一遍)?(?:节目)?{NAME}")
SHOW = re.compile(rf"(?P<verb>查看|忘掉|忘记)节目{NAME}")
MAX_PROGRAMS = 8


@dataclass(frozen=True)
class Program:
    name: str
    rule: str
    task: Task


def dispatch(text: str, book: dict[str, Program]) -> Answer | Program | None:
    """Never replay resolved steps, send a lesson to a provider or store raw conversations."""
    if text.rstrip("?") in ("有哪些节目", "记住了哪些节目", "节目列表", "你学会了什么节目"):
        if book:
            return Answer("本窗口的节目有" + "、".join(book) + "。说「查看节目」加名称可查看规则。")
        return Answer("还没有节目。试试「记住节目星光，如果有红球就弹小星星，否则弹欢乐颂」。")
    if teach := TEACH.fullmatch(text):
        name, rule = teach["name"], teach["rule"]
        if language.NO.search(name) or re.search(r"弹|夹|放|然后|确认|再|执行|表演|节目|忘掉", name):
            raise ValueError("请用两到八个汉字给节目取名，例如「星光」。")
        if name in book:
            raise ValueError(f"节目「{name}」已经存在，需要先说「忘掉节目{name}」才能重新教。")
        if len(book) >= MAX_PROGRAMS:
            raise ValueError("当前窗口已记住八个节目，可先忘掉一个再教。")
        task = language.parse(rule)
        if task.preview or not (task.actions or task.otherwise):
            raise ValueError("请用明确的任务来教节目，预览不会被保存。")
        book[name] = Program(name, rule, task)
        return Answer(f"已在本窗口记住「{name}」。说「表演{name}」时我会根据当时的桌面重新规划。")
    if show := SHOW.fullmatch(text):
        name = show["name"]
        if name not in book:
            return Answer(f"本窗口还没有节目「{name}」。")
        if show["verb"] == "查看":
            return Answer(f"节目「{name}」的规则是「{book[name].rule}」。")
        del book[name]
        return Answer(f"已忘掉节目「{name}」。")
    preview = language.PREVIEW.match(text)
    query = text[preview.end() :] if preview else text
    if preview and query.startswith("节目"):
        query = "表演" + query
    if call := CALL.fullmatch(query):
        program = book.get(call["name"])
        if program is None:
            return Answer("未找到这个节目。说「有哪些节目」可以查看。")
        return replace(program, task=replace(program.task, preview=bool(preview)))
    if re.search(r"表演|演出|记住|教你|(?:学习|学会|查看|忘掉|忘记)(?:一个)?节目", text):
        return Answer("可说「记住节目星光，如果有红球就弹小星星，否则弹欢乐颂」，再单独说「表演星光」。")
    return None
