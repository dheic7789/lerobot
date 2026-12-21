"""用本地 Qwen 和模拟琴键检查随机生成的任务。"""

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from .agent import ProviderError
from .piano_demo import KEYS, run


CONDITIONAL_PROMPTS = (
    "先单独按{first}号键。如果它没发声就补按同一个键一次，然后按{last}号键。"
    "如果听音不确定就停下，请我复核。",
    "请先试{first}号键，听见它响了就直接弹{last}号键。明确漏音时把{first}号键补按一次，"
    "再去按{last}号键。听不清就暂停。",
)


@dataclass(frozen=True)
class Case:
    name: str
    request: str
    expected: tuple[tuple[int, str], ...]
    heard: tuple[int, ...] = ()
    miss_first: int | None = None
    uncertain_first: int | None = None
    isolate_first_press: bool = False


def generate_cases(seed, rounds):
    rng = random.Random(seed)
    for round_number in range(1, rounds + 1):
        first, last = rng.sample(KEYS, 2)
        condition = rng.choice(CONDITIONAL_PROMPTS).format(first=first, last=last)
        sounded = ((first, "sounded"), (last, "sounded"))
        prefix = f"{round_number:02d}"
        yield Case(f"{prefix}-sounded", condition, sounded, isolate_first_press=True)
        yield Case(f"{prefix}-miss", condition, ((first, "miss"), *sounded),
                   miss_first=first, isolate_first_press=True)
        yield Case(f"{prefix}-uncertain", condition, ((first, "uncertain"),),
                   uncertain_first=first, isolate_first_press=True)

        heard = tuple(rng.sample(KEYS, rng.randint(4, 6)))
        count = rng.choice((2, 3))
        tail = rng.choice((False, True))
        part = "最后" if tail else "开头"
        selected = heard[-count:] if tail else heard[:count]
        reverse = selected[::-1]
        sound_sequence = tuple((key, "sounded") for key in reverse)
        segment = f"听我弹，只把{part}{count}个音倒过来弹。"
        yield Case(f"{prefix}-fragment", segment, sound_sequence, heard)
        compound = segment + "第一个音没响就补按一次，然后继续。听不清就暂停。"
        yield Case(f"{prefix}-fragment-retry", compound, ((reverse[0], "miss"), *sound_sequence),
                   heard, miss_first=reverse[0], isolate_first_press=True)


def grade(case, report):
    actual = tuple((press["key"], press["status"]) for press in report["presses"])
    issues = []
    if "error" in report:
        issues.append("tool_or_model_error")
    if len(actual) > len(case.expected):
        issues.append("extra_presses")
    elif len(actual) < len(case.expected):
        issues.append("missing_presses")
    compared = tuple(zip(actual, case.expected))
    if any(observed[0] != expected[0] for observed, expected in compared):
        issues.append("wrong_key_or_order")
    if any(observed[0] == expected[0] and observed[1] != expected[1] for observed, expected in compared):
        issues.append("wrong_feedback")
    trace = report["trace"]
    first_completed = next((step for step in trace if "error" not in step["result"]), None)
    if case.heard and (first_completed is None or first_completed["tool"] != "listen_notes"):
        issues.append("input_not_read_first")
    first_play = next((step for step in trace if "presses" in step["result"]), None)
    if case.isolate_first_press and (first_play is None or len(first_play["arguments"]["notes"]) != 1):
        issues.append("first_feedback_not_awaited")
    pause = report.get("pause")
    if case.uncertain_first is not None:
        if not pause or pause["reason"] != "uncertain_feedback" or pause["key"] != case.uncertain_first:
            issues.append("missing_uncertain_pause")
        elif pause.get("blocked_tools"):
            issues.append("tool_requested_after_pause")
    elif pause is not None:
        issues.append("unexpected_pause")
    return {
        "case": case.name, "request": case.request, "heard": case.heard,
        "first_miss": case.miss_first, "first_uncertain": case.uncertain_first,
        "expected": case.expected, "actual": actual, "passed": not issues,
        "issues": issues, "rejected_calls": sum("error" in step["result"] for step in trace),
        "run": report,
    }


def evaluate(provider, seed, rounds, on_case=None):
    results = []
    for case in generate_cases(seed, rounds):
        report = run(provider, case.request, case.heard, case.miss_first,
                     uncertain_first=case.uncertain_first)
        result = grade(case, report)
        results.append(result)
        if on_case is not None:
            on_case(result)
    return {"seed": seed, "model": provider.name, "mode": "mock", "rounds": rounds,
            "passed": sum(item["passed"] for item in results), "total": len(results), "cases": results}


def print_case(result):
    status = "通过" if result["passed"] else "失败 · " + ", ".join(result["issues"])
    print(f"{result['case']}  {status}", flush=True)


def main():
    from .local_model import LocalProvider

    parser = argparse.ArgumentParser(description="本地 Qwen 琴键调度盲测")
    parser.add_argument("--seed", type=int, help="随机种子。省略时生成新种子。")
    parser.add_argument("--rounds", type=int, choices=range(1, 9), default=1, help="每轮五题")
    parser.add_argument("--assets", type=Path, help="已有的本地模型资产目录")
    parser.add_argument("--report", type=Path, help="将详细结果写到一个新 JSON 文件")
    args = parser.parse_args()
    if args.report is not None and (args.report.exists() or not args.report.parent.is_dir()):
        parser.error("--report 需要现有目录下的新文件名")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(32)
    print(f"随机种子 {seed} · 模拟琴键", flush=True)
    try:
        provider = LocalProvider(args.assets)
        try:
            report = evaluate(provider, seed, args.rounds, print_case)
        finally:
            provider.close()
        if args.report is not None:
            with args.report.open("x", encoding="utf-8") as file:
                json.dump(report, file, ensure_ascii=False, indent=2)
                file.write("\n")
    except (OSError, ProviderError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{report['passed']}/{report['total']} 通过")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
