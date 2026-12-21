"""Evidence checks for the separate stage terminal. Evidence is never user permission."""

from ..arm_trials import trial_index, verify_trial
from ..commission import JogPlan
from ..preflight import JOINT_IDS, VOLTAGE_WINDOW_V
from .recipe import unit


def joint_trials(arm, jaw, port, start, limits, ranges, digest):
    """Require individual one-step receipts and complete post-release readbacks."""
    records = trial_index(arm)
    if set(records) != set(range(1, 6)):
        raise ValueError("需要本机 J1–J5 每个关节独立的一步验收记录。")
    if jaw is not None:
        if not isinstance(jaw, dict) or jaw.get("operator_verified") is not True:
            raise ValueError("夹爪还未通过空载一步独立复检。")
        records[6] = jaw
    for j, record in records.items():
        ref = JogPlan(port, j, start, limits, start[j - 1], ranges, digest)
        verify_trial(record, ref, combined=True)


def acceptance(book, cycle, result):
    return {
        "version": 1,
        "kind": "observed_stage_unit",
        "operator_verified": True,
        "unit": cycle.name,
        "cycle_sha256": cycle.identity,
        "outcome": result,
        "observation": "sounded" if cycle.piano else "placed",
    }


def verified(book, record):
    if (
        not isinstance(record, dict)
        or record.get("kind") != "observed_stage_unit"
        or type(record.get("version")) is not int
        or record.get("version") != 1
        or record.get("operator_verified") is not True
    ):
        raise ValueError("只接受独立单键或单件取放验收记录。")
    cycle = unit(book, record.get("unit"))
    result = record.get("outcome")
    if not isinstance(result, dict):
        raise ValueError("缺少单项结果。")
    low, high = result.get("lowest_voltage_v"), result.get("highest_voltage_v")
    position = result.get("position_after_release")
    if (
        record.get("cycle_sha256") != cycle.identity
        or record.get("observation") != ("sounded" if cycle.piano else "placed")
        or result.get("teaching_sha256") != book.identity
        or result.get("port") != book.port
        or result.get("units") != [cycle.name]
        or result.get("torque_release_confirmed") is not True
        or not isinstance(position, (list, tuple))
        or len(position) != len(JOINT_IDS)
        or any(type(v) is not int for v in position)
        or tuple(position) != book.at("park")
        or type(low) not in (int, float)
        or type(high) not in (int, float)
        or not VOLTAGE_WINDOW_V[0] <= low <= high <= VOLTAGE_WINDOW_V[1]
    ):
        raise ValueError("单项验收与示教、回读或独立观察不一致，请重新核对。")
    return cycle.name


def missing(book, segments, proofs):
    tested = {verified(book, proof) for proof in proofs}
    return sorted({cycle.name for segment in segments for cycle in segment.units} - tested)
