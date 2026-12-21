"""Validated one-joint evidence. A trial never authorizes a different motor."""
from .commission import MAX_DELTA, JogPlan, check_joint
from .preflight import JOINT_IDS, VOLTAGE_WINDOW_V


def trial_index(trial):
    if trial is None:
        return {}
    if not isinstance(trial,dict):
        raise ValueError("点动记录格式错误。")
    if "kind" in trial or "records" in trial:
        if set(trial)!={"kind","version","records"} or trial.get("kind")!="joint_trials" or (
                type(trial.get("version")) is not int or trial.get("version")!=1):
            raise ValueError("多关节验收文件格式无效。")
        records = trial["records"]
        if not isinstance(records,list) or not 1<=len(records)<=5:
            raise ValueError("验收文件应包含 1–5 个不同关节的记录。")
    else:
        records = [trial]
    result = {}
    for record in records:
        j = record.get("joint") if isinstance(record,dict) else None
        if type(j) is not int or j not in range(1,6) or j in result:
            raise ValueError("验收关节无效或重复。")
        result[j] = record
    return result


def combine_trials(previous, record):
    trials = trial_index(previous)
    trials.update(trial_index(record))
    if len(trials)==1:
        return record
    return {"kind":"joint_trials", "version":1, "records":[trials[j] for j in sorted(trials)]}


def same_limits(value, expected):
    return (isinstance(value,(tuple,list)) and len(value)==len(expected)
            and all(isinstance(pair,(list,tuple)) and all(type(v) is int for v in pair)
                    and tuple(pair)==limit for pair,limit in zip(value,expected,strict=True)))


def _check_readings(record, plan):
    """Validate all six final readings and their relationship to the original position."""
    before = record.get("preflight_joint_steps")
    readings = record.get("last_readings")
    if not (isinstance(before,(list,tuple)) and len(before)==6 and all(type(x) is int for x in before)
            and before[plan.joint-1]==record["start_steps"] and isinstance(readings,dict)
            and set(readings)=={str(j) for j in JOINT_IDS}):
        raise ValueError("点动记录缺少完整的六轴复核。请独立复核该关节。")
    for j in JOINT_IDS:
        row = readings[str(j)]
        expected = record["target_steps"] if j==plan.joint else before[j-1]
        if (not isinstance(row,dict) or type(row.get("id")) is not int or row["id"]!=j
                or type(row.get("position_steps")) is not int or row["position_steps"]!=expected
                or type(row.get("torque_register")) is not int or row["torque_register"]!=0
                or type(row.get("voltage_v")) not in (int,float)
                or not record["lowest_voltage_v"]<=row["voltage_v"]<=record["highest_voltage_v"]
                or not same_limits([row.get("internal_limits_steps")],[plan.internal_limits[j-1]])):
            raise ValueError(f"验收记录中的 J{j} 位置、扭矩、电压或内部限位与复核不符。")
        check_joint(row,plan.ranges)


def verify_trial(record, plan, *, combined=False):
    if not isinstance(record, dict):
        raise ValueError("点动记录格式错误。")
    if "internal_limits" in record and not same_limits(record["internal_limits"],plan.internal_limits):
        raise ValueError("点动时的内部限位与当前不一致。")
    target = record.get("target_steps")
    start = record.get("start_steps")
    low, high = plan.ranges[plan.joint]
    minimum = record.get("lowest_voltage_v")
    maximum = record.get("highest_voltage_v",minimum)
    if (record.get("status") != "completed" or record.get("port") != plan.port
            or record.get("software_ranges_sha256") != plan.ranges_sha256
            or record.get("torque_release_confirmed") is not True
            or record.get("torque_released") is not True
            or record.get("joint") != plan.joint or type(record.get("joint")) is not int
            or type(target) is not int or type(start) is not int
            or not (low <= start <= high and low <= target <= high)
            or type(minimum) not in (float,int) or type(maximum) not in (float,int)
            or not VOLTAGE_WINDOW_V[0] <= minimum <= maximum <= VOLTAGE_WINDOW_V[1]
            or type(record.get("position_after_release_steps")) is not int
            or type(record.get("position_before_release_steps")) is not int
            or not 1 <= abs(target-start) <= MAX_DELTA
            or record.get("position_after_release_steps") != target
            or record.get("position_before_release_steps") != target):
        raise ValueError("缺少同端口、同范围、同关节的成功点动与释放记录。")
    if combined and (abs(target-start)!=1 or "internal_limits" not in record):
        raise ValueError("组合验收需要每个关节独立的一步记录和内部限位。")
    if combined or "last_readings" in record:
        if "highest_voltage_v" not in record:
            raise ValueError("点动记录缺少电压上限。")
        _check_readings(record,plan)


def checked_trials(trial, port, before, limits, ranges, digest):
    records = trial_index(trial)
    for joint,record in records.items():
        reference = JogPlan(port,joint,before,limits,before[joint-1],ranges,digest)
        verify_trial(record,reference,combined=len(records)>1)
    return records
