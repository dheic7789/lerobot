"""Recognize a position test and two explicit named routes for Mock."""

from dataclasses import dataclass
import re

from .motion_plan import POSE_NAMES, parse_route


POSE_WORDS = "|".join(sorted(POSE_NAMES, key=len, reverse=True))
POSITION_TEST = re.compile(
    rf"(?:如果|假如|若|要是)\s*(?:模拟机械臂|机械臂|本轮起点|当前位置|它)?\s*"
    rf"(?:现在|当前|目前|此刻)?\s*(?P<comparison>不在|没在|在|位于|处于)\s*"
    rf"(?P<pose>{POSE_WORDS})", re.IGNORECASE,
)
START_CHECK = re.compile(r"^先(?:看看|查看|看|读取|确认)(?:本轮起点|当前位置|当前工位)[，,。；;]\s*")
THEN = re.compile(r"^(?:[，,]\s*(?:就|则|那么)?|就|则|那么)\s*")
OTHERWISE = re.compile(r"否则|不然")
HOLD = re.compile(
    r"(?:(?:就)?保持(?:当前位置|原地|不动)|(?:原地)?不动|停在当前位置|(?:不要|不许|别)(?:移动|动))"
    r"(?:[，,]\s*(?:不要|不许|别)移动)?"
)
REPORT = re.compile(r"(?:请)?(?:说出?|告诉我|回答|报告|汇报|读出)[^，,。；;！？?!。]+[。！？?!]?")


@dataclass(frozen=True)
class NamedCondition:
    pose: str
    negated: bool
    when_true: tuple[str, ...]
    when_false: tuple[str, ...]
    report_only: bool


def _route(branch):
    branch = branch.strip(" \t\r\n，,。；;！？?!")
    if HOLD.fullmatch(branch):
        return ()
    return tuple(parse_route(branch))


@dataclass(frozen=True)
class NamedClauses:
    pose: str
    negated: bool
    yes: str
    no: str | None
    report_only: bool


def split_named_condition(text):
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text.strip())
    if POSITION_TEST.search(text) is None:
        return None
    request = START_CHECK.sub("", text, count=1)
    condition = POSITION_TEST.match(request)
    tail = request[condition.end():].lstrip() if condition else ""
    connector = THEN.match(tail)
    if connector is None:
        raise ValueError("工位条件或动作不清楚。")
    branches = OTHERWISE.split(tail[connector.end():])
    if len(branches) > 2:
        raise ValueError("只支持一个工位条件和一个否则分支。")
    report_only = len(branches) == 1 and REPORT.fullmatch(branches[0]) is not None
    return NamedClauses(
        pose=POSE_NAMES[condition["pose"].lower()],
        negated=condition["comparison"] in {"不在", "没在"},
        yes=branches[0],
        no=branches[1] if len(branches)==2 else None,
        report_only=report_only,
    )


def parse_named_condition(text):
    clauses = split_named_condition(text)
    if clauses is None:
        return None
    return NamedCondition(
        pose=clauses.pose,
        negated=clauses.negated,
        when_true=() if clauses.report_only else _route(clauses.yes),
        when_false=_route(clauses.no) if clauses.no is not None else (),
        report_only=clauses.report_only,
    )
