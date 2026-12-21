"""固定工位（空爪观察 -> 取笔 -> 画短横 -> 放笔 -> 弹琴）示教模型与离线路径编译器。

纯离线模块：不访问串口、相机或麦克风。
核心安全不变量：
1. 所有示教点与编译后的每一中间点，绝不超出 joint_ranges.json 软件边界；
   除起点脱边保护（由 return_view 管控）外，常规运动全程保留 MARGIN=8 步安全带。
2. 严禁在改变夹爪 J6 开度的同时移动臂体 J1–J5。
3. 相机像素（locate_pen）只用于布尔对齐核对与偏差报告，绝不直接换算为舵机步数。
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from pathlib import Path
import re

from .commission import checked_snapshot
from .fixed_round import SONGS
from .preflight import JOINT_IDS, load_ranges, valid_bounds
from .stage.recipe import Point
from .stage.sheet import fingerprint
from .stage.teaching import GRIP_DRIFT, MARGIN
from .strict_json import read_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RANGES = ROOT.parent / "期末作业-弹钢琴/config/joint_ranges.json"
DEFAULT_RIG_PATH = ROOT / "runtime/chess-rig/fixed_rig.json"
DEFAULT_OBSERVE_EVIDENCE = (
    ROOT / "runtime/chess-rig/observations/board_view_empty-20261217-161854-407989.json"
)

ARM_JOINTS = range(1, 6)
MAX_STEP_ARM = 16
MAX_STEP_JAW = 16
# 单段相邻示教点之间允许的最大关节跨度（超过需添加人工避障过渡点 via，避免长距离盲目插值碰撞）
MAX_SPAN_ARM = 320
MAX_SPAN_JAW = 120
MIN_GRIP_DELTA = 4

# 终局三首曲目实际使用到的琴键集合（机胜 1 3 5 8，人胜 5 3 2 1，和棋 1 3 2 1）
ENDING_KEYS = tuple(sorted({k for song in SONGS.values() for k in song.keys}))

POSE_NAME_RE = re.compile(
    r"board_view_empty|pen_up|pen_open|pen_hold|piano_view"
    r"|scan_(?:pen|piano)"
    r"|to_(?:pen|board|piano)_[1-9]"
    r"|cell[1-9]_(?:a_up|a_down|b_down|b_up)"
    r"|key[1-8]_(?:up|down)"
)

MODE_RE = re.compile(r"pen|cell[1-9]|key[1-8]|piano_(?:win|lose|draw)|round")


@dataclass(frozen=True)
class PenReference:
    """固定横放笔座的视觉参考（整幅已转正图像的像素坐标，仅用于核对，不发舵机）。"""

    roi_xywh: tuple[int, int, int, int]
    center_px: tuple[float, float]
    axis_deg: float
    max_center_px: float = 35.0
    max_angle_deg: float = 15.0

    def to_dict(self) -> dict:
        return {
            "roi_xywh": list(self.roi_xywh),
            "center_px": [round(float(self.center_px[0]), 2), round(float(self.center_px[1]), 2)],
            "axis_deg": round(float(self.axis_deg), 2),
            "max_center_px": float(self.max_center_px),
            "max_angle_deg": float(self.max_angle_deg),
        }


@dataclass(frozen=True)
class FixedRigBook:
    """绑定单一端口、单一软件范围与内部限位的固定工位示教表。"""

    port: str
    limits: tuple[tuple[int, int], ...]
    ranges: tuple[tuple[int, int], ...]
    digest: str
    poses: dict[str, tuple[int, ...]]
    pen_ref: PenReference | None
    identity: str

    def at(self, name: str) -> tuple[int, ...]:
        if name not in self.poses:
            raise ValueError(f"缺少固定工位示教点：{name}")
        return self.poses[name]

    @property
    def ranges_map(self) -> dict[int, tuple[int, int]]:
        return dict(zip(JOINT_IDS, self.ranges, strict=True))

    def has(self, name: str) -> bool:
        return name in self.poses


@dataclass(frozen=True)
class FixedRoutes:
    """预编译的固定工位平滑路径集合，所有路径点均已通过软件范围与步长校验。"""

    mode: str
    observe_pose: tuple[int, ...]
    pickup: tuple[Point, ...]
    putback: tuple[Point, ...]
    # draws[0..8] 对应第 1..9 格从 pen_up（已夹笔）出发 -> 落笔画横抬笔 -> 回到 pen_up
    draws: tuple[tuple[Point, ...], ...]
    to_piano: tuple[Point, ...]
    from_piano: tuple[Point, ...]
    # keys[k] 对应从 piano_view 出发 -> key{k}_up -> down -> up -> piano_view
    keys: dict[int, tuple[Point, ...]]
    scan_to: dict[str, tuple[Point, ...]]
    scan_back: dict[str, tuple[Point, ...]]


def parse_pen_ref(raw) -> PenReference | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("pen_ref 格式无效")
    roi = raw.get("roi_xywh")
    center = raw.get("center_px")
    axis = raw.get("axis_deg")
    if (
        not isinstance(roi, (list, tuple))
        or len(roi) != 4
        or any(isinstance(v, bool) or not isinstance(v, int) for v in roi)
        or roi[2] < 16
        or roi[3] < 16
        or roi[0] < 0
        or roi[1] < 0
    ):
        raise ValueError("pen_ref.roi_xywh 须为有效非负整数四元组")
    if (
        not isinstance(center, (list, tuple))
        or len(center) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in center)
    ):
        raise ValueError("pen_ref.center_px 须为二维坐标")
    if isinstance(axis, bool) or not isinstance(axis, (int, float)) or not -90.0 <= float(axis) <= 90.0:
        raise ValueError("pen_ref.axis_deg 须在 [-90, 90] 内")
    max_center = float(raw.get("max_center_px", 35.0))
    max_angle = float(raw.get("max_angle_deg", 15.0))
    if max_center <= 0 or max_angle <= 0:
        raise ValueError("pen_ref 容差必须为正数")
    return PenReference(
        roi_xywh=(int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
        center_px=(float(center[0]), float(center[1])),
        axis_deg=float(axis),
        max_center_px=max_center,
        max_angle_deg=max_angle,
    )


def _axis_diff_deg(a: float, b: float) -> float:
    """无方向直线轴角（周期 180°）的最小夹角。"""
    diff = abs(float(a) - float(b)) % 180.0
    return min(diff, 180.0 - diff)


def check_pen_alignment(detected: dict, ref: PenReference) -> tuple[bool, dict]:
    """核对 FixedCamera.locate_pen 检出的笔杆是否位于已示教笔座参考容差内。"""
    if not isinstance(detected, dict) or "center_px" not in detected or "axis_deg" not in detected:
        raise ValueError("笔杆检测结果缺少必要字段")
    cx, cy = float(detected["center_px"][0]), float(detected["center_px"][1])
    rx, ry = ref.center_px
    dx, dy = cx - rx, cy - ry
    dist_px = (dx * dx + dy * dy) ** 0.5
    angle_diff = _axis_diff_deg(float(detected["axis_deg"]), ref.axis_deg)
    ok = dist_px <= ref.max_center_px and angle_diff <= ref.max_angle_deg
    detail = {
        "ok": ok,
        "center_px": [round(cx, 2), round(cy, 2)],
        "ref_center_px": [round(rx, 2), round(ry, 2)],
        "center_error_px": round(dist_px, 2),
        "max_center_px": ref.max_center_px,
        "axis_deg": round(float(detected["axis_deg"]), 2),
        "ref_axis_deg": round(ref.axis_deg, 2),
        "angle_error_deg": round(angle_diff, 2),
        "max_angle_deg": ref.max_angle_deg,
    }
    return ok, detail


def _check_pose_bounds(name: str, values: tuple[int, ...], ranges: dict[int, tuple[int, int]]):
    if len(values) != 6 or any(type(v) is not int for v in values):
        raise ValueError(f"{name} 须为 6 个整数步数")
    for j, v in enumerate(values, 1):
        lo, hi = ranges[j]
        if j in ARM_JOINTS:
            if not lo + MARGIN <= v <= hi - MARGIN:
                raise ValueError(f"{name} 的 J{j}={v} 距软件边界不足 {MARGIN} 步（安全带 {lo+MARGIN}–{hi-MARGIN}）")
        else:
            if not lo <= v <= hi:
                raise ValueError(f"{name} 的 J6={v} 超出软件范围 {lo}–{hi}")


def parse_fixed_rig(data: dict, ranges: dict[int, tuple[int, int]], digest: str) -> FixedRigBook:
    if (
        not isinstance(data, dict)
        or data.get("kind") != "fixed_desk_rig"
        or data.get("version") != 1
    ):
        raise ValueError("固定工位示教文件格式无效（需要 kind=fixed_desk_rig, version=1）")
    wc = data.get("workcell")
    if (
        not isinstance(wc, dict)
        or wc.get("software_ranges_sha256") != digest
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not isinstance(wc.get("port"), str)
        or not re.fullmatch(r"COM[1-9][0-9]*", wc["port"], re.IGNORECASE)
    ):
        raise ValueError("固定工位示教与当前软件范围摘要或串口不匹配")
    raw_limits = wc.get("internal_limits")
    if (
        not isinstance(raw_limits, list)
        or len(raw_limits) != 6
        or any(not isinstance(pair, list) or len(pair) != 2 or not valid_bounds(pair) for pair in raw_limits)
    ):
        raise ValueError("示教表内部限位格式无效")
    for j, (lo, hi) in enumerate(raw_limits, 1):
        if not lo <= ranges[j][0] < ranges[j][1] <= hi:
            raise ValueError(f"J{j} 软件范围超出示教记录的舵机内部限位")

    raw_poses = data.get("poses")
    if not isinstance(raw_poses, dict) or "board_view_empty" not in raw_poses:
        raise ValueError("固定工位示教表必须包含空爪观察位 board_view_empty")

    poses: dict[str, tuple[int, ...]] = {}
    for name, vals in raw_poses.items():
        if not isinstance(name, str) or not POSE_NAME_RE.fullmatch(name):
            raise ValueError(f"不支持的示教点名称：{name}")
        if not isinstance(vals, list) or len(vals) != 6 or any(type(v) is not int for v in vals):
            raise ValueError(f"{name} 读数格式无效")
        tup = tuple(vals)
        _check_pose_bounds(name, tup, ranges)
        poses[name] = tup

    empty_jaw = poses["board_view_empty"][5]
    # 校验空爪类姿态夹爪开度一致
    for name, vals in poses.items():
        if name in ("pen_up", "pen_open", "piano_view") or name.startswith(("scan_", "to_pen_", "to_piano_", "key")):
            if abs(vals[5] - empty_jaw) > GRIP_DRIFT:
                raise ValueError(f"{name} 的空爪开度 J6={vals[5]} 与观察位 {empty_jaw} 偏差超过 {GRIP_DRIFT} 步")

    # 校验取笔夹持姿态：pen_hold 与 pen_open 必须同臂姿、仅变化 J6
    held_only_poses = [n for n in poses if n.startswith(("cell", "to_board_"))]
    if held_only_poses and "pen_hold" not in poses:
        raise ValueError(f"存在持笔点位（如 {held_only_poses[0]}）时必须先记录 pen_hold")
    if "pen_hold" in poses:
        if "pen_open" not in poses:
            raise ValueError("存在 pen_hold 时必须先记录 pen_open")
        open_p, hold_p = poses["pen_open"], poses["pen_hold"]
        if any(abs(a - b) > GRIP_DRIFT for a, b in zip(open_p[:5], hold_p[:5], strict=True)):
            raise ValueError("pen_hold 与 pen_open 的 J1–J5 偏移超过 2 步，请保持臂体静止仅闭合夹爪")
        jaw_delta = abs(hold_p[5] - open_p[5])
        if jaw_delta < MIN_GRIP_DELTA or jaw_delta > MAX_SPAN_JAW:
            raise ValueError(f"pen_hold 夹爪变化 {jaw_delta} 步异常（需 {MIN_GRIP_DELTA}–{MAX_SPAN_JAW} 步）")
        held_jaw = hold_p[5]
        for name in held_only_poses:
            vals = poses[name]
            if abs(vals[5] - held_jaw) > GRIP_DRIFT:
                raise ValueError(f"{name} 的持笔开度 J6={vals[5]} 与 pen_hold ({held_jaw}) 不一致")

    pen_ref = parse_pen_ref(data.get("pen_ref"))
    return FixedRigBook(
        port=wc["port"].upper(),
        limits=tuple((int(lo), int(hi)) for lo, hi in raw_limits),
        ranges=tuple(ranges[j] for j in JOINT_IDS),
        digest=digest,
        poses=poses,
        pen_ref=pen_ref,
        identity=fingerprint(data),
    )


def load_fixed_rig(rig_path: Path = DEFAULT_RIG_PATH, ranges_path: Path = DEFAULT_RANGES) -> FixedRigBook:
    ranges, digest = load_ranges(ranges_path)
    data, _ = read_config(rig_path)
    return parse_fixed_rig(data, ranges, digest)


def normalize_mode(mode: str) -> str:
    if not isinstance(mode, str) or not MODE_RE.fullmatch(mode):
        raise ValueError(f"不支持的固定工位模式：{mode}（仅支持 pen、cell1-9、key1-8、piano_win/lose/draw、round）")
    return mode


def required_poses_for_mode(mode: str) -> tuple[str, ...]:
    mode = normalize_mode(mode)
    base = ["board_view_empty"]
    if mode == "pen":
        return tuple(base + ["pen_up", "pen_open", "pen_hold"])
    if mode.startswith("cell"):
        return tuple(
            base
            + ["pen_up", "pen_open", "pen_hold"]
            + [f"{mode}_{s}" for s in ("a_up", "a_down", "b_down", "b_up")]
        )
    if mode.startswith("key"):
        return tuple(base + ["piano_view", f"{mode}_up", f"{mode}_down"])
    if mode.startswith("piano_"):
        result_key = {"piano_win": "X", "piano_lose": "O", "piano_draw": "draw"}[mode]
        keys = sorted(set(SONGS[result_key].keys))
        names = base + ["piano_view"]
        for k in keys:
            names.extend((f"key{k}_up", f"key{k}_down"))
        return tuple(names)
    # 完整对局 round
    names = base + ["pen_up", "pen_open", "pen_hold"]
    for n in range(1, 10):
        names.extend(f"cell{n}_{s}" for s in ("a_up", "a_down", "b_down", "b_up"))
    names.append("piano_view")
    for k in ENDING_KEYS:
        names.extend((f"key{k}_up", f"key{k}_down"))
    return tuple(names)


def interpolate_leg(
    label: str,
    start: tuple[int, ...],
    end: tuple[int, ...],
    ranges: dict[int, tuple[int, int]],
) -> tuple[Point, ...]:
    """在两个已校验的示教点之间生成平滑、逐点过软件安全带校验的子步列表。"""
    arm_deltas = [abs(a - b) for a, b in zip(start[:5], end[:5], strict=True)]
    jaw_delta = abs(start[5] - end[5])
    if max(arm_deltas) > 0 and jaw_delta > 0:
        raise ValueError(f"{label} 试图同时移动臂体(J1–J5)和夹爪(J6)，已拒绝")
    if max(arm_deltas) == 0 and jaw_delta == 0:
        return ()

    if jaw_delta > 0:
        if jaw_delta > MAX_SPAN_JAW:
            raise ValueError(f"{label} 夹爪跨度 {jaw_delta} 步超出上限 {MAX_SPAN_JAW}")
        count = ceil(jaw_delta / MAX_STEP_JAW)
        points = []
        before = start
        lo6, hi6 = ranges[6]
        for i in range(1, count + 1):
            u = i / count
            j6 = round(start[5] + (end[5] - start[5]) * u)
            if not lo6 <= j6 <= hi6 or abs(j6 - before[5]) > MAX_STEP_JAW:
                raise ValueError(f"{label} 夹爪子步越界或步幅过大")
            vals = start[:5] + (j6,)
            if vals != before:
                points.append(Point(f"{label}_{i}", vals))
            before = vals
        return tuple(points)

    span = max(arm_deltas)
    if span > MAX_SPAN_ARM:
        raise ValueError(f"{label} 单段臂体跨度 {span} 步超过 {MAX_SPAN_ARM}，请添加人工过渡点 via")
    count = ceil(span * 1.5 / MAX_STEP_ARM)
    points = []
    before = start
    for i in range(1, count + 1):
        u = i / count
        t = u * u * (3 - 2 * u)
        vals = tuple(round(a + (b - a) * t) for a, b in zip(start[:5], end[:5], strict=True)) + (start[5],)
        for j in ARM_JOINTS:
            lo, hi = ranges[j]
            a, b = before[j - 1], vals[j - 1]
            if min(a, b) < lo + MARGIN or max(a, b) > hi - MARGIN or abs(a - b) > MAX_STEP_ARM:
                raise ValueError(f"{label} 第 {i} 段 J{j} 路径越界或单步增量超过 {MAX_STEP_ARM}")
        if vals != before:
            points.append(Point(f"{label}_{i}", vals))
        before = vals
    return tuple(points)


def _chain(waypoints: list[tuple[str, tuple[int, ...]]], ranges: dict[int, tuple[int, int]]) -> tuple[Point, ...]:
    steps: list[Point] = []
    for (name_a, pos_a), (name_b, pos_b) in zip(waypoints, waypoints[1:], strict=False):
        steps.extend(interpolate_leg(f"{name_a}_to_{name_b}", pos_a, pos_b, ranges))
    return tuple(steps)


def _via_points(book: FixedRigBook, prefix: str, grip: int) -> list[tuple[str, tuple[int, ...]]]:
    names = [f"{prefix}_{i}" for i in range(1, 10) if f"{prefix}_{i}" in book.poses]
    expected = [f"{prefix}_{i + 1}" for i in range(len(names))]
    if names != expected:
        raise ValueError(f"过渡点 {prefix}_* 编号必须从 1 连续递增")
    return [(n, book.at(n)[:5] + (grip,)) for n in names]


def compile_fixed_routes(book: FixedRigBook, *, mode: str = "round") -> FixedRoutes:
    """按选定验收模式预编译并全量校验轨迹。任何缺失或越界在触碰舵机前即报错。"""
    mode = normalize_mode(mode)
    missing = [name for name in required_poses_for_mode(mode) if not book.has(name)]
    if missing:
        raise ValueError(f"模式 {mode} 缺少 {len(missing)} 个示教点，首先缺少：{missing[0]}")

    ranges = book.ranges_map
    obs = book.at("board_view_empty")
    empty_jaw = obs[5]

    def pose(name: str, grip: int) -> tuple[str, tuple[int, ...]]:
        return name, book.at(name)[:5] + (grip,)

    # 可选 J1 扫视位（仅在已示教时编译）
    scan_to: dict[str, tuple[Point, ...]] = {}
    scan_back: dict[str, tuple[Point, ...]] = {}
    for area in ("pen", "piano"):
        key = f"scan_{area}"
        if book.has(key):
            scan_pose = pose(key, empty_jaw)
            scan_to[area] = _chain([("board_view_empty", obs), scan_pose], ranges)
            scan_back[area] = _chain([scan_pose, ("board_view_empty", obs)], ranges)

    pickup: tuple[Point, ...] = ()
    putback: tuple[Point, ...] = ()
    draws: list[tuple[Point, ...]] = [() for _ in range(9)]

    need_pen = mode == "pen" or mode.startswith("cell") or mode == "round"
    if need_pen:
        held_jaw = book.at("pen_hold")[5]
        via_pen = _via_points(book, "to_pen", empty_jaw)
        p_up_open = pose("pen_up", empty_jaw)
        p_open = pose("pen_open", empty_jaw)
        # 严禁臂体偏移：夹紧时沿用 pen_open 的 J1–J5，只改变 J6 至 held_jaw
        p_hold = ("pen_hold", book.at("pen_open")[:5] + (held_jaw,))
        p_up_hold = pose("pen_up", held_jaw)

        pickup = _chain(
            [("board_view_empty", obs), *via_pen, p_up_open, p_open, p_hold, p_up_hold],
            ranges,
        )
        putback = _chain(
            [p_up_hold, p_hold, p_open, p_up_open, *reversed(via_pen), ("board_view_empty", obs)],
            ranges,
        )

        # 编译短横路径（每格仅 4 点：a_up -> a_down -> b_down -> b_up，起止均在持笔 pen_up）
        target_cells = (
            [int(mode[4:])]
            if mode.startswith("cell")
            else list(range(1, 10))
            if mode == "round"
            else []
        )
        via_board = _via_points(book, "to_board", held_jaw)
        for n in target_cells:
            a_up = pose(f"cell{n}_a_up", held_jaw)
            a_down = pose(f"cell{n}_a_down", held_jaw)
            b_down = pose(f"cell{n}_b_down", held_jaw)
            b_up = pose(f"cell{n}_b_up", held_jaw)
            if a_down[1] == b_down[1]:
                raise ValueError(f"第 {n} 格短横起止落笔点完全重合，请重新示教")
            if a_up[1] == a_down[1] or b_up[1] == b_down[1]:
                raise ValueError(f"第 {n} 格短横悬空与落笔点完全重合，请重新示教")
            draws[n - 1] = _chain(
                [p_up_hold, *via_board, a_up, a_down, b_down, b_up, *reversed(via_board), p_up_hold],
                ranges,
            )

    to_piano: tuple[Point, ...] = ()
    from_piano: tuple[Point, ...] = ()
    keys_routes: dict[int, tuple[Point, ...]] = {}

    need_piano = mode.startswith(("key", "piano_")) or mode == "round"
    if need_piano:
        via_piano = _via_points(book, "to_piano", empty_jaw)
        pv = pose("piano_view", empty_jaw)
        to_piano = _chain([("board_view_empty", obs), *via_piano, pv], ranges)
        from_piano = _chain([pv, *reversed(via_piano), ("board_view_empty", obs)], ranges)
        if mode.startswith("key"):
            target_keys = [int(mode[3:])]
        elif mode.startswith("piano_"):
            result_key = {"piano_win": "X", "piano_lose": "O", "piano_draw": "draw"}[mode]
            target_keys = sorted(set(SONGS[result_key].keys))
        else:
            target_keys = list(ENDING_KEYS)
        seen_downs = set()
        for k in target_keys:
            k_up = pose(f"key{k}_up", empty_jaw)
            k_down = pose(f"key{k}_down", empty_jaw)
            if k_up[1] == k_down[1]:
                raise ValueError(f"第 {k} 键上方与按下位置完全重合，请重新示教")
            if k_down[1][:5] in seen_downs:
                raise ValueError(f"第 {k} 键按下位置与其他琴键重复，请重新示教")
            seen_downs.add(k_down[1][:5])
            keys_routes[k] = _chain([pv, k_up, k_down, k_up, pv], ranges)

    return FixedRoutes(
        mode=mode,
        observe_pose=obs,
        pickup=pickup,
        putback=putback,
        draws=tuple(draws),
        to_piano=to_piano,
        from_piano=from_piano,
        keys=keys_routes,
        scan_to=scan_to,
        scan_back=scan_back,
    )


def _extract_sample_joints(sample: dict) -> tuple[str, list[int], list[list[int]]]:
    """严格按关节 ID 1..6 提取并校验只读样本的位置与内部限位。"""
    if not isinstance(sample, dict):
        raise ValueError("观察位样本格式无效")
    port = sample.get("port")
    if not isinstance(port, str) or not re.fullmatch(r"COM[1-9][0-9]*", port, re.IGNORECASE):
        raise ValueError("观察位样本缺少有效 COM 端口")
    snap = sample.get("snapshot")
    rows = snap.get("joints") if isinstance(snap, dict) else None
    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError("观察位样本缺少完整 6 轴读数")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("观察位关节行格式无效")
        jid = row.get("id")
        pos = row.get("position_steps")
        lim = row.get("internal_limits_steps")
        if (
            type(jid) is not int
            or jid not in JOINT_IDS
            or jid in by_id
            or type(pos) is not int
            or not isinstance(lim, list)
            or len(lim) != 2
            or not valid_bounds(lim)
        ):
            raise ValueError("观察位关节编号、步数或内部限位无效")
        by_id[jid] = (pos, [lim[0], lim[1]])
    positions = [by_id[j][0] for j in JOINT_IDS]
    limits = [by_id[j][1] for j in JOINT_IDS]
    return port.upper(), positions, limits


def init_rig_from_observation(
    obs_path: Path = DEFAULT_OBSERVE_EVIDENCE,
    ranges_path: Path = DEFAULT_RANGES,
) -> dict:
    """从已核对的空爪观察位原始只读记录初始化固定工位示教字典（不修改原记录）。"""
    ranges, digest = load_ranges(ranges_path)
    obs, _ = read_config(obs_path)
    if (
        not isinstance(obs, dict)
        or obs.get("name") != "board_view_empty"
        or obs.get("status") != "stable_read_only"
        or not isinstance(obs.get("samples"), list)
        or len(obs["samples"]) < 3
    ):
        raise ValueError("观察位记录不是有效的 stable_read_only 快照")
    port, positions, limits = _extract_sample_joints(obs["samples"][-1])
    for sample in obs["samples"][-3:]:
        s_port, s_pos, s_lim = _extract_sample_joints(sample)
        if s_pos != positions:
            raise ValueError("观察位末三次复读不一致")
        if s_port != port or s_lim != limits:
            raise ValueError("观察位末三次串口或内部限位不一致")
        s_digest = sample.get("software_ranges_sha256")
        if s_digest is not None and s_digest != digest:
            raise ValueError("观察位样本的软件范围摘要与当前配置不一致")
    data = {
        "kind": "fixed_desk_rig",
        "version": 1,
        "workcell": {
            "port": port,
            "internal_limits": limits,
            "software_ranges_sha256": digest,
        },
        "poses": {
            "board_view_empty": positions,
        },
        "pen_ref": None,
    }
    parse_fixed_rig(data, ranges, digest)
    return data


def status_summary(book: FixedRigBook) -> dict:
    """汇总各阶段示教完备度，方便现场按最短路线逐项采集与验收。"""
    modes = ("pen", "cell5", "piano_win", "piano_lose", "piano_draw", "round")
    readiness = {}
    for m in modes:
        req = required_poses_for_mode(m)
        miss = [p for p in req if not book.has(p)]
        need_ref = m in ("pen", "cell5", "round") and book.pen_ref is None
        readiness[m] = {
            "ready": (not miss) and (not need_ref),
            "missing_poses": miss,
            "missing_pen_ref": need_ref,
        }
    return {
        "port": book.port,
        "pose_count": len(book.poses),
        "saved_poses": sorted(book.poses),
        "has_pen_ref": book.pen_ref is not None,
        "ending_keys": list(ENDING_KEYS),
        "readiness": readiness,
    }
