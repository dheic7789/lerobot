"""Physical chess choreography. No servo targets originate in a camera or a model."""
import re
from dataclasses import dataclass
from time import monotonic
import numpy as np

from .chess_music import Game, WIN, OTHER, decide_move, ending, melody_pixels
from .let_me_win import Mercy, choose_with_mercy
from .robot import check_cancel
from .stage.recipe import MAX_JAW, MAX_LEG, SETTLE, Point
from .stage.teaching import GRIP_DRIFT


TRIAL_NAME = re.compile(r"pen|cell[1-9]|key[1-8]")


def normalize_trial(*, pen_only=False, trial=None):
    if pen_only and trial not in (None, "pen"):
        raise ValueError("单项验收参数冲突，请只指定一种验收模式。")
    target = "pen" if pen_only else trial
    if target is not None and (not isinstance(target, str) or not TRIAL_NAME.fullmatch(target)):
        raise ValueError("不支持的单项验收目标，仅支持 pen、cell1-9 或 key1-8。")
    return target


def required_poses(trial=None):
    target = normalize_trial(trial=trial)
    if target == "pen":
        yield from ("park", "pen_up", "pen_open", "pen_hold")
        return
    if target and target.startswith("cell"):
        yield from ("park", "pen_up", "pen_open", "pen_hold", "board_view")
        for corner in "abcd":
            for z in ("up", "down"):
                yield f"{target}_{corner}_{z}"
        return
    if target and target.startswith("key"):
        yield from ("park", "piano_view", f"{target}_up", f"{target}_down")
        return
    yield from ("park","pen_up","pen_open","pen_hold","board_view")
    for n in range(1,10):
        for corner in "abcd":
            for z in ("up","down"):
                yield f"cell{n}_{corner}_{z}"
    yield "piano_view"
    for k in sorted(set(WIN.keys+OTHER.keys)):
        yield f"key{k}_up"
        yield f"key{k}_down"


@dataclass(frozen=True)
class Routes:
    pickup: tuple
    draws: tuple
    putback: tuple
    turn: tuple
    keys: dict
    home: tuple


def compile_routes(book,*,pen_only=False,trial=None):
    """Validate every possible branch before touching the first servo."""
    target=normalize_trial(pen_only=pen_only,trial=trial)
    required=tuple(required_poses(target))
    missing=[p for p in required if p not in book.poses]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 个示教位置，首先需要 {missing[0]}。")
    opened=book.at("park")[5]

    def pose(name, grip):
        return Point(name,book.at(name)[:5]+(grip,))

    def path(start, *points):
        for p in points:
            delta=[abs(x-y) for x,y in zip(start.position,p.position,strict=True)]
            if max(delta)<=2*SETTLE or max(delta[:5])>MAX_LEG or delta[5]>MAX_JAW:
                raise ValueError(f"{start.name} 到 {p.name} 间距超出允许范围。")
            if delta[5] and max(delta[:5]):
                raise ValueError("夹爪只能在臂体静止时单独开合。")
            start=p
        return tuple(points)

    def via(prefix,grip):
        names=[f"{prefix}{i}" for i in range(1,10) if f"{prefix}{i}" in book.poses]
        if names!=[f"{prefix}{i+1}" for i in range(len(names))]:
            raise ValueError("中间示教点编号不连续。")
        return [pose(n,grip) for n in names]

    park=pose("park",opened)
    if target and target.startswith("key"):
        k=int(target[3:])
        piano=pose("piano_view",opened)
        turn=path(park,*via("turn",opened),piano)
        home=path(piano,*reversed(turn[:-1]),park)
        up=pose(f"key{k}_up",opened)
        keys={k:path(piano,up,pose(f"key{k}_down",opened),up,piano)}
        return Routes((),(),(),turn,keys,home)

    held=book.at("pen_hold")[5]
    if any(abs(a-b)>GRIP_DRIFT for a,b in zip(book.at("pen_hold")[:5],book.at("pen_open")[:5])):
        raise ValueError("夹笔时臂体偏移，请重新示教。")
    close=Point("pen_hold",book.at("pen_open")[:5]+(held,))
    lift=path(park,pose("pen_up",opened),pose("pen_open",opened),close,pose("pen_up",held))
    if target=="pen":
        return Routes(lift,(),path(lift[-1],*reversed(lift[:-1]),park),(),{},())
    view=pose("board_view",held)
    pickup=path(park,*lift,*via("carry",held),view)
    putback=path(view,*reversed(pickup[:-1]),park)
    if target and target.startswith("cell"):
        n=int(target[4:])
        points=[]
        contacts=set()
        for corner in "abcd":
            label=f"cell{n}_{corner}_"
            up,down=pose(label+"up",held),pose(label+"down",held)
            if down.position in contacts:
                raise ValueError("不同笔画端点的示教位置重复。")
            contacts.add(down.position)
            points.extend((up,down) if corner in "ac" else (down,up))
        draws=tuple(path(view,*points,view) if i==n else () for i in range(1,10))
        return Routes(pickup,draws,putback,(),{},())

    piano=pose("piano_view",opened)
    turn=path(park,*via("turn",opened),piano)
    home=path(piano,*reversed(turn[:-1]),park)
    draws=[]
    contacts=set()
    for n in range(1,10):
        # a/b: top left to bottom right, c/d: top right to bottom left.
        points=[]
        for corner in "abcd":
            label=f"cell{n}_{corner}_"
            up,down=pose(label+"up",held),pose(label+"down",held)
            if down.position in contacts:
                raise ValueError("不同笔画端点的示教位置重复。")
            contacts.add(down.position)
            points.extend((up,down) if corner in "ac" else (down,up))
        draws.append(path(view,*points,view))
    keys={}
    for k in range(1,9):
        key=f"key{k}"
        if k not in WIN.keys+OTHER.keys and not any(key+s in book.poses for s in ("_up","_down")):
            continue
        up=pose(key+"_up",opened)
        keys[k]=path(piano,up,pose(key+"_down",opened),up,piano)
    return Routes(pickup,tuple(draws),putback,turn,keys,home)


def check_scene(reference,current,count):
    """The wrist must return to the corresponding taught view for this check."""
    if count==8 and any(s.get("labels")!=list("1234567i") for s in (reference,current)):
        raise ValueError("琴键次序不匹配。")
    w,h=reference["resolution"]
    if [w,h]!=current["resolution"] or (w,h)!=(1280,720):
        raise ValueError("相机分辨率与示教不一致。")
    a,b=(np.asarray(s["upright_px"],dtype=float) for s in (reference,current))
    for arr in (a,b):
        if arr.shape!=(count,2) or not np.isfinite(arr).all() or (arr<0).any() or (arr>=[w,h]).any():
            raise ValueError("图像坐标不完整。")
    pitch=np.min(np.linalg.norm(np.diff(a,axis=0),axis=1))
    if pitch<12 or np.max(np.linalg.norm(a-b,axis=1))>min(6.,.08*pitch):
        raise ValueError("棋盘或琴键偏离示教位置，已停止。请核对支架、纸张和琴的位置。")


class Round:
    """Run a single round under supervision, with the same grip between moves."""
    def __init__(self,routes,layout,camera,cancel,reach,confirm,notify,listen,mercy_flag=None):
        self.paths,self.layout,self.camera=routes,layout,camera
        self.cancel,self.reach,self.confirm=cancel,reach,confirm
        self.notify,self.listen=notify,listen
        self.game=Game()
        self.index=0
        self.mercy=Mercy()
        self.mercy_flag=mercy_flag   # 界面「让我一步」按钮设置的 Event

    def ask(self,message):
        check_cancel(self.cancel)
        if self.confirm(message) is not True:
            raise ValueError("已停止，未执行下一段。")
        check_cancel(self.cancel)

    def ask_mercy(self):
        """JARVIS 回合前检查玩家是否已点「让我一步」。不弹窗、不打断对局。"""
        if not self.mercy.available or len(self.game.moves)<self.mercy.min_moves:
            return False
        if self.mercy_flag is None or not self.mercy_flag.is_set():
            return False
        ok,text=self.mercy.request(len(self.game.moves))
        if ok:
            self.say(text)
        return ok

    def follow(self,path):
        for point in path:
            check_cancel(self.cancel)
            self.index+=1
            self.reach(point,self.index)

    def board(self):
        obs=self.camera.board(self.cancel)
        check_scene(self.layout["board"],obs.centers,9)
        return obs.board

    def keys(self):
        obs=self.camera.piano(self.cancel)
        check_scene(self.layout["piano"],obs,8)
        return obs

    def say(self,message):
        self.notify(message,self.game.board,self.game.pending)

    def run(self,*,pen_only=False,trial=None):
        target=normalize_trial(pen_only=pen_only,trial=trial)
        p,g=self.paths,self.game
        if target and target.startswith("key"):
            key=int(target[3:])
            label="i" if key==8 else str(key)
            self.say(f"空爪转向电子琴，准备验收第 {label} 键")
            self.follow(p.turn)
            self.keys()
            self.ask(f"确认夹爪已空、琴键位置无误且运动区清空，允许按键 {label} 并用麦克风核对")
            self.keys()
            self.say(f"正在验收按键 · {label}")
            path=p.keys[key]
            self.follow(path[:1])
            note=self.listen(lambda:self.follow(path[1:3]))
            self.follow(path[3:])
            self.say("单键测试完成，正在回位")
            self.follow(p.home)
            return dict(task="key_trial",target=target,key=key,expected=key,
                        heard=note,pitch_verified=note==key)

        self.say("正在夹取横放的笔")
        self.follow(p.pickup[:4])
        self.ask("确认笔杆已离桌、没有滑动，允许继续" if target!="pen" else
                 "确认放笔区域清空，允许原路放回并松爪")
        if target=="pen":
            self.follow(p.putback)
            return dict(task="pen_return",target="pen",grip_verified=False)
        self.follow(p.pickup[4:])
        if target and target.startswith("cell"):
            cell_num=int(target[4:])
            cell=cell_num-1
            before=self.board()
            g.board=tuple(before)
            if before[cell]:
                raise ValueError(f"第 {cell_num} 格已有笔迹，请清空或换纸后再验收。")
            g.pending=cell
            self.say(f"准备验收第 {cell_num} 格画 X")
            self.ask(f"确认笔已夹稳、手已离开，允许在第 {cell_num} 格画 X")
            if self.board()!=before:
                raise ValueError("落笔前棋盘有变化。")
            self.follow(p.draws[cell])
            after=self.board()
            g.board=tuple(after)
            g.pending=None
            mark_ok=after[cell]=="X" and all(a==b for i,(a,b) in enumerate(zip(before,after)) if i!=cell)
            self.say("单格画 X 已完成，准备放笔" if mark_ok else "未在目标格检出清晰 X，先原路放笔")
            self.ask("确认放笔区域清空，允许沿原路放回笔")
            self.follow(p.putback)
            return dict(task="cell_trial",target=target,cell=cell_num,before=before,
                        after=after,observed_mark=after[cell],mark_verified=mark_ok)

        if any(self.board()):
            raise ValueError("开局需要空棋盘。")
        self.ask("确认笔已夹稳、笔尖朝向纸面，机械臂已让开棋盘")
        while not g.outcome[0]:
            self.say("轮到你画 O")
            self.ask("画好一个 O，手和笔离开运动区后确认")
            g.observe(self.board())
            if g.outcome[0]:
                break
            self.ask_mercy()
            cell,_=choose_with_mercy(g.board,self.mercy)
            g.suggest(cell)
            self.say(f"准备在第 {cell+1} 格画 X")
            self.ask(f"确认手已离开，允许画第 {cell+1} 格 X")
            if self.board()!=g.board:
                raise ValueError("落笔前棋盘有变化。")
            self.follow(p.draws[cell])
            # A sent trajectory is not proof of a mark. Never retry blindly.
            g.observe(self.board())
        score=ending(g.board)
        self.say("终局已确认，准备放笔")
        self.ask("确认放笔区域清空，允许沿原路放回笔")
        self.follow(p.putback)
        self.ask("确认笔已放稳、夹爪已空，允许转向琴")
        self.say("转向电子琴，重新定位八个琴键")
        self.follow(p.turn)
        melody_pixels(score,self.keys())
        self.ask(f"确认琴键位置和运动区，允许演奏《{score.name}》并用麦克风核对")
        heard=[]
        for key,beats in zip(score.keys,score.beats,strict=True):
            self.keys()
            self.say(f"正在弹奏《{score.name}》 · "+("i" if key==8 else str(key)))
            path=p.keys[key]
            self.follow(path[:1])
            start=monotonic()
            note=self.listen(lambda:self.follow(path[1:3]))
            self.follow(path[3:])
            heard.append(note)
            if note!=key:
                raise ValueError(f"第 {len(heard)} 音未通过听音核对，已停止。")
            self.cancel.wait(max(0,beats*60/score.bpm-(monotonic()-start)))
        self.follow(p.home)
        return dict(moves=[i+1 for i in g.moves],board=g.board,result=g.outcome[0],
                    expected=score.keys,heard=tuple(heard))
