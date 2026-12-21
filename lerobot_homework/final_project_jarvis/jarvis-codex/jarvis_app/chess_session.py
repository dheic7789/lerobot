"""Explicitly commissioned arm session for the chess window. Never auto-select a port."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from time import monotonic

import numpy as np
from .arm_route import fresh, journal
from .chess_arm import Round, compile_routes, check_scene, normalize_trial, required_poses
from .commission import open_bus
from .concert import pitch
from .preflight import capture, load_ranges, save_report
from .robot import RealRobot, RobotError, check_cancel
from .stage.approval import joint_trials
from .stage.supervised import _Motion
from .stage.teaching import build, parse_book
from .strict_json import read_config


def classify_note(audio,rate):
    """Classify a physical press without using the expected note."""
    window,hop=int(.16*rate),int(.04*rate)
    votes=Counter()
    for start in range(0,len(audio)-window+1,hop):
        k=pitch(audio[start:start+window].copy(),rate,.0003)
        if k is not None:
            votes[k]+=1
    if votes:
        key,n=votes.most_common(1)[0]
        if n>=3 and n*2>sum(votes.values()):
            return key
    return None


def listen_press(press):
    """No synthesizer or speaker, and no persistent audio."""
    import sounddevice as sd
    rate=int(sd.query_devices(kind="input")["default_samplerate"])
    samples=[]
    errors=[]
    def collect(data,frames,time,status):
        if status:
            errors.append(True)
        samples.append(data[:,0].copy())
    with sd.InputStream(samplerate=rate,channels=1,dtype="float32",callback=collect):
        press()
    if not samples or errors:
        raise ValueError("按键收音不完整。")
    return classify_note(np.concatenate(samples),rate)


def _point_reports(root,target):
    folder=root/"points"
    names=list(required_poses(target))
    prefix="carry" if target.startswith("cell") else "turn" if target.startswith("key") else None
    if prefix:
        for i in range(1,10):
            if (folder/f"{prefix}{i}.json").exists():
                names.append(f"{prefix}{i}")
    loaded={name:read_config(folder/(name+".json"))[0] for name in names}
    return [(name,loaded[name]["report"]) for name in names],loaded


def load_rig(root,port,*,pen_only=False,trial=None):
    target=normalize_trial(pen_only=pen_only,trial=trial)
    ranges,digest=load_ranges(root/"ranges.json")
    layout={}
    if target is None or (root/"book.json").exists():
        data=read_config(root/"book.json")[0]
        book=parse_book(data,ranges,digest)
        if target is None or target.startswith(("cell","key")):
            layout=read_config(root/"layout.json")[0]
            if layout.get("teaching_sha256")!=book.identity:
                raise ValueError("取景基准与示教不匹配。")
    else:
        reports,loaded=_point_reports(root,target)
        data=build(reports,ranges,digest)
        book=parse_book(data,ranges,digest)
        if target.startswith("cell"):
            layout={"board":loaded["board_view"].get("scene")}
        elif target.startswith("key"):
            layout={"piano":loaded["piano_view"].get("scene")}
    if book.port!=port:
        raise ValueError("指定串口与现场示教不一致。")
    routes=compile_routes(book,trial=target)
    if target is None or target.startswith("cell"):
        check_scene(layout["board"],layout["board"],9)
    if target is None or target.startswith("key"):
        check_scene(layout["piano"],layout["piano"],8)
    joint_trials(read_config(root/"arm.json")[0],read_config(root/"jaw.json")[0],
                 port,book.at("park"),book.limits,ranges,digest)
    return book,routes,layout,ranges


class Watching:
    """Only the session thread touches the bus, including during human turns."""
    def __init__(self,motion,view,pool):
        self.motion,self.view,self.pool=motion,view,pool

    def monitor(self,fn,*args):
        future=self.pool.submit(fn,*args)
        deadline=monotonic()+60
        try:
            while not wait([future],timeout=.15).done:
                if monotonic()>deadline:
                    raise ValueError("等待超时，已终止本局。")
                self.motion.stationary()
            self.motion.stationary()
            return future.result()
        except BaseException:
            self.motion.cancel.set()
            raise

    def board(self,cancel):
        return self.monitor(self.view.board,cancel)

    def piano(self,cancel):
        return self.monitor(self.view.piano,cancel)


def _start_prompt(target):
    if target=="pen":
        return "只验收取放笔。确认笔杆对准示教位、夹爪路径无障碍、手已离开，允许夹笔抬起"
    if target and target.startswith("cell"):
        n=target[4:]
        return f"只验收第 {n} 格画 X。确认横放笔杆对准示教位、第 {n} 格为空、清场后允许取笔"
    if target and target.startswith("key"):
        k=int(target[3:])
        label="i" if k==8 else str(k)
        return f"只验收第 {label} 键弹奏。确认夹爪已空、琴位无障碍、清场后允许转向琴"
    return "确认已逐项验收本局全部路径，横放笔杆对准示教位，清场后允许取笔"


def run_session(root,port,view,cancel,confirm,notify,*,authorized=False,pen_only=False,trial=None):
    if authorized is not True:
        raise ValueError("真机操作需要 --confirm。")
    target=normalize_trial(pen_only=pen_only,trial=trial)
    root.mkdir(exist_ok=True,parents=True)
    stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path=root/f"round-{stamp}.jsonl"
    motion=None
    with path.open("x",encoding="utf8") as log:
        try:
            book,routes,layout,ranges=load_rig(root,port,trial=target)
            journal(log,status="configured",port=port,teaching=book.identity,
                    pen_only=target=="pen",trial=target)
            if confirm(f"确认 {port}、独立供电、全程支撑、可立即断电、工具与示教一致，允许只读检查") is not True:
                raise ValueError("未确认预检。")
            check_cancel(cancel)
            report=capture(RealRobot(port),ranges,book.digest)
            journal(log,status="preflight",report=report)
            book.live_match(report)
            if confirm(_start_prompt(target)) is not True:
                raise ValueError("未确认启动动作。")
            fresh(report)
            check_cancel(cancel)
            with ThreadPoolExecutor(max_workers=1) as pool, open_bus(port) as bus:
                motion=_Motion(bus,book,cancel,log)
                watch=Watching(motion,view,pool)
                def approve(msg):
                    ok=watch.monitor(confirm,msg)
                    journal(log,status="operator",message=msg,accepted=ok is True)
                    return ok
                def update(msg,board,pending):
                    journal(log,status="progress",message=msg,board=board,pending=pending)
                    notify(msg,board,pending)
                def hear(press):
                    note=listen_press(press)
                    journal(log,status="microphone",note=note)
                    return note
                game=Round(routes,layout,watch,cancel,motion.reach,approve,update,hear,
                           mercy_flag=getattr(view,"mercy_flag",None))
                try:
                    motion.start()
                    result=game.run(trial=target)
                finally:
                    motion.release()
                actual=motion.stationary(exact=True,cleanup=True)
            evidence_rel=None
            if target is not None:
                evidence_path=root/"trials"/f"trial-{target}-{stamp}.json"
                evidence_path.parent.mkdir(exist_ok=True,parents=True)
                evidence={
                    "version":1,
                    "kind":"chess_trial_evidence",
                    "target":target,
                    "port":port,
                    "teaching_sha256":book.identity,
                    "software_ranges_sha256":book.digest,
                    "park_position":list(book.at("park")),
                    "position_after_release":list(actual),
                    "torque_release_confirmed":motion.released,
                    "lowest_voltage_v":motion.low,
                    "highest_voltage_v":motion.high,
                    "log_file":path.name,
                    "operator_verified":False,
                    "result":result,
                }
                save_report(evidence_path,evidence)
                evidence_rel=str(evidence_path.relative_to(root)).replace("\\","/")
                result=dict(result,evidence_file=evidence_rel)
            journal(log,status="completed",released=motion.released,
                    position_after_release=list(actual),trial=target,
                    minimum_v=motion.low,maximum_v=motion.high,**result)
            return result
        except BaseException as error:
            journal(log,status="failed",code=getattr(error,"code",type(error).__name__),
                    phase=motion.phase if motion else "setup",released=motion.released if motion else None,
                    last=motion.last if motion else {},unconfirmed=sorted(motion.pending_release) if motion else [])
            if motion and motion.pending_release:
                raise RobotError("release","释放未确认，请立即独立断电。") from error
            raise
