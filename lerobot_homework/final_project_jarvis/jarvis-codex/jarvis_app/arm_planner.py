"""Search only named, recorded states. Planning never generates a joint target."""
from heapq import heappop, heappush
import re

from .arm_types import Intent
from .commission import MAX_DELTA
from .motion_plan import MAX_WAYPOINTS, POSE_LABELS, POSE_NAMES


NAMES = "|".join(sorted(POSE_NAMES,key=len,reverse=True))
VIA = re.compile(
    rf"(?:请|帮我)?(?:去|到|回到|回|移动到|前往)(?P<goal>{NAMES}),?"
    r"(?:允许|可以)(?:经过已记录的工位|中转|途经已知工位)")
AUTO = re.compile(rf"(?:请|帮我)?(?:自动选路|选条路线|自己选路)(?:去|前往|到|回|回到)(?P<goal>{NAMES})")
TOUR = re.compile(
    r"(?:请|帮我)?(?:用最少的步数|尽量少动,?)?(?:巡视|巡查|走遍|访问|走一遍)"
    r"(?:所有|全部|每个)(?:已记录的|已知的)?工位(?:一遍|一次)?"
    r"(?:,?(?:最后|然后|再)?(?P<back>回原位|回到原位|回到起点|回到出发点))?"
    r"(?:,?(?P<via>允许中转|可以中转))?")
REACHABLE = re.compile(r"(?:现在|目前|从这里|当前)?(?:能到达哪些工位|哪些工位可达|能直接去哪里|能直接去哪些工位|可达工位)[?]?")


def edge_cost(ctx, source, target):
    """Sum absolute register deltas. This is not physical distance or energy."""
    poses = ctx.profile.poses
    delta = {j:abs(a-b) for j,(a,b) in enumerate(zip(poses[source],poses[target],strict=True),1) if a!=b}
    if not delta:
        return None
    if ctx.accepted is not None:
        if len(delta)!=1:
            return None
        joint,steps = next(iter(delta.items()))
        if joint==6 or joint not in ctx.accepted or steps>min(MAX_DELTA,ctx.profile.max_step):
            return None
    return sum(delta.values())


def search(ctx, *, visit=(), goal=None, allow_transfer=False):
    """Dijkstra over (station, visited set), prioritizing step count, then leg count."""
    start = ctx.require_position()
    names = tuple(name for name in POSE_LABELS if name in ctx.profile.poses)
    required = set(visit)
    if not required.issubset(names) or (goal is not None and goal not in names):
        raise ValueError("请先记录目标工位。")
    edges = {src:{dst:edge_cost(ctx,src,dst) for dst in names} for src in names}
    # A named start counts as visited. Returning to it is a separate final goal.
    frontier = [(0,0,(),start)]
    best = {}
    while frontier:
        cost,length,path,node = heappop(frontier)
        seen = frozenset((start,)+path)
        state = (node,seen,length)
        if state in best:
            continue
        best[state] = cost
        if required.issubset(seen) and (goal is None or node==goal):
            return path, cost
        if length==MAX_WAYPOINTS:
            continue
        for neighbor,distance in edges[node].items():
            if distance is None:
                continue
            if not allow_transfer:
                last = neighbor == goal and required.issubset(seen)
                if not last and (neighbor not in required or neighbor in seen):
                    continue
            heappush(frontier,(cost+distance,length+1,path+(neighbor,),neighbor))
    return None


def route_request(text, ctx):
    match = VIA.fullmatch(text) or AUTO.fullmatch(text)
    tour = TOUR.fullmatch(text)
    reachable = REACHABLE.fullmatch(text)
    if not (match or tour or reachable):
        return None
    source = ctx.require_position()
    if reachable:
        adjacent,indirect,unavailable = [],[],[]
        for name in ctx.profile.poses:
            if name==source:
                continue
            path = search(ctx,goal=name,allow_transfer=True)
            group = unavailable if not path else adjacent if len(path[0])==1 else indirect
            group.append(POSE_LABELS[name])
        return Intent("reply","按当前工位和已验收范围，直达：" + ("、".join(adjacent) or "无")
                      + "。允许中转时还可到达：" + ("、".join(indirect) or "无")
                      + "。没有可核对路线：" + ("、".join(unavailable) or "无") + "。")
    if match:
        goal = POSE_NAMES[match["goal"]]
        path = search(ctx,goal=goal,allow_transfer=True)
    else:
        back = tour["back"]
        goal = None if not back else "home" if "原位" in back else source
        path = search(ctx,visit=tuple(ctx.profile.poses),goal=goal,allow_transfer=bool(tour["via"]))
    if path is None:
        raise ValueError("现有工位没有满足条件的路线。请核对已验收关节、工位间距和是否允许中转。")
    route,cost = path
    if not route:
        return Intent("reply","当前位置已满足要求。")
    reason = (f"从{POSE_LABELS[source]}出发，按关节总步数最少选路，共 {len(route)} 段、"
              f"{cost} 步。只使用已知工位，请核对整条路线。")
    return Intent("motion",reason,route,source="工位选路")
