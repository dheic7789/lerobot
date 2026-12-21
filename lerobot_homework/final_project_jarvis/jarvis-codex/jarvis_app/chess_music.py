"""One game of noughts and crosses, with independently adjudicated music."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import importlib.util
import json
import os
import sys
from pathlib import Path

from .audio.process import run_text_process
from .stage.music import phrase
from .connect_k import DEFAULT, Rules

COURSE = Path(__file__).resolve().parents[2] / "期末项目"
spec = importlib.util.spec_from_file_location("course_ttt", COURSE / "ttt_logic.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
EMPTY = ("",)*9
@dataclass(frozen=True)
class Fanfare:
    # Chess playback only. The historical seven-key teaching book has no high C.
    name: str = "胜利号角"
    keys: tuple = (1,3,5,8)
    beats: tuple = (1,1,1,1.5)
    bpm: int = 96
    style: str = "明朗"


WIN = Fanfare()
OTHER = phrase((5,3,2,1),"下局再见")
WRIST_BACKEND = "dshow"


@dataclass(frozen=True)
class PaperReading:
    board: tuple
    centers: dict


def pixel_plan(observation,indices):
    """Pixel references for this observation only. No physical pose is inferred."""
    return [dict(number=i+1,upright_px=observation["upright_px"][i],
                 sensor_px=observation["sensor_px"][i]) for i in indices]


def melody_pixels(score,keyboard):
    if keyboard.get("labels")!=list("1234567i") or any(
            len(keyboard.get(k,[]))!=8 for k in ("upright_px","sensor_px")):
        raise ValueError("琴键不完整，请重新找琴。")
    return pixel_plan(keyboard,[key-1 for key in score.keys])


@dataclass(frozen=True)
class GridReading:
    cols: int
    rows: int
    area: float
    margin: int

    @property
    def message(self):
        framing="格区可能被裁切" if self.margin<0 else "格区已入镜"
        return f"收到画面 · 标定纸 {self.cols}×{self.rows} 个内角点，格区约占 {self.area:.0f}%。{framing}。"


@dataclass(frozen=True)
class FrameReading:
    width: int
    height: int
    luma: float

    @property
    def message(self):
        hint="画面很暗" if self.luma<30 else "画面很亮" if self.luma>235 else "暂未辨清九宫格线，请检查阴影和反光"
        return f"已收到画面 · {self.width}×{self.height} 像素 · {hint}。"


def _camera_log(result):
    """No file paths, camera identifiers or pixel data in diagnostics."""
    now=datetime.now(timezone.utc)
    record={"time_utc":now.isoformat(),"arm_motion":False,
            "source":"windows_camera" if result.get("manual") else result.get("backend","direct")}
    if "grid" in result:
        record.update(status="grid",grid=result["grid"])
        if not result["grid"]["inner_corners"]:
            record["status"]="frame"
    elif "piano" in result:
        record.update(status="piano",piano=result["piano"])
    elif "board" in result:
        record.update(status="board",occupied=sum(bool(cell) for cell in result["board"]))
    else:
        record.update(status="failed",code=result.get("error","unknown"))
    folder=Path(__file__).resolve().parents[1]/"runtime"/"chess-camera"
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/now.strftime("%Y%m%d-%H%M%S-%f.json")).open("x",encoding="utf8") as f:
        json.dump(record,f)


def read_wrist(cancel, *, probe=False):
    return scan_board({"camera":"GENERAL WEBCAM","backend":WRIST_BACKEND,"probe":probe,"centers":True},cancel)


def find_piano(cancel):
    return scan_board({"camera":"GENERAL WEBCAM","backend":WRIST_BACKEND,"piano":True},cancel)


def scan_board(request,cancel):
    # On this PC a venv launcher and its descendants were denied camera access.
    python=Path(sys._base_executable).with_name("python.exe") if os.name=="nt" else Path(sys.executable)
    worker=Path(__file__).with_name("board_camera.py")
    result={"error":"interrupted"}
    # The audio worker's minimal environment omits Windows' common-data roots.
    # Without SystemDrive, WinRT created a literal %SystemDrive% in the worktree.
    camera_env={key:os.environ[key] for key in (
        "SystemDrive","ProgramData","ProgramFiles","ProgramFiles(x86)",
        "CommonProgramFiles","CommonProgramFiles(x86)","ALLUSERSPROFILE","ComSpec"
    ) if key in os.environ} if "camera" in request else {}
    try:
        raw=run_text_process([str(python) if python.is_file() else sys.executable,
                              "-P","-E","-B","-X","utf8",str(worker)],json.dumps(request),cancel,15,"棋盘识别",
                             values=camera_env)
        result=json.loads(raw)
    finally:
        if request.get("camera")=="GENERAL WEBCAM" or request.get("manual"):
            result["manual"]=bool(request.get("manual"))
            result["backend"]=request.get("backend",WRIST_BACKEND)
            try:
                _camera_log(result)
            except OSError:
                pass
    if "piano" in result and request.get("piano"):
        return result["piano"]
    if "grid" in result:
        g=result["grid"]
        if not g["inner_corners"]:
            return FrameReading(*g["resolution"],g["mean_luma"])
        return GridReading(*g["pattern"],g["grid_area_pct"],g["est_min_edge_px"])
    messages={"piano_missing":"请让 8 个红色音名和黑键全部入镜，再点「相机找琴」。",
              "piano_multiple":"同时发现多排琴键，请只保留一架琴。",
              "piano_unstable":"琴或相机在移动，稳住后再点「相机找琴」。",
              "grid_missing":"暂未辨清九宫格线，请检查阴影和反光。",
              "highlights":"大片区域接近纯白，格线不清。请避开直射光再拍。",
              "ink":"有一格笔迹不清，请把 O 画闭合、X 画交叉，避开格线。",
              "gripper":"夹爪挡住了格内笔迹区，暂不判棋。请核对棋盘取景位置。",
              "camera":"外接相机未返回画面。",
              "access":"Windows 拒绝相机访问（0x80070005）。",
              "opencv_version":"当前 OpenCV 不支持按摄像头名称查找设备。",
              "open_dshow":"DirectShow 无法打开外接相机。",
              "open_msmf":"Media Foundation 无法打开外接相机。",
              "no_frame":"外接相机已打开，未收到完整画面。",
              "changed":"相机连接已变化，停止读取。",
              "missing":"未找到唯一的 GENERAL WEBCAM，请检查外接相机连接。",
              "format":"请选择 16 MB 内的 JPG 或 PNG。",
              "unstable":"棋盘还在变化，请等手离开后再拍。"}
    if "board" not in result:
        raise ValueError(messages.get(result.get("error"),"无法读取棋盘，请检查 OpenCV 和照片。"))
    board=tuple(result["board"])
    judge(board)
    if request.get("centers") and "upright_px" in result:
        return PaperReading(board,{k:result[k] for k in ("resolution","upright_px","sensor_px")})
    return board


@lru_cache(maxsize=6000)
def judge(board, config=DEFAULT):
    """Reject impossible states even when the input is a complete photo."""
    if len(board)!=config.n**2 or any(c not in ("","X","O") for c in board):
        raise ValueError("棋盘格式不正确。")
    o,x=board.count("O"),board.count("X")
    if o-x not in (0,1):
        raise ValueError("请按 O 先手、X 后手的顺序落子。")
    lines = [line for line in config.lines() if board[line[0]] and all(board[i]==board[line[0]] for i in line)]
    if lines:
        mark = board[lines[0][0]]
        # 终局所有获胜窗口必须能由同一手产生，包括长连和交叉双胜。
        if not set(lines[0]).intersection(*lines[1:]) or (mark=="O") != (o>x):
            raise ValueError("棋盘出现冲突，无法判定胜负。")
        return mark,lines[0]
    return ("draw" if not rules.available(board) else ""),()


def ending(board, config=DEFAULT):
    result,_=judge(tuple(board),config)
    if not result:
        raise ValueError("棋局尚未结束。")
    return WIN if result=="X" else OTHER


def put(board,index,mark,config=DEFAULT):
    if type(index) is not int or not 0<=index<len(board) or board[index]:
        raise ValueError("请在空格落子。")
    if judge(board,config)[0] or mark!=("O" if board.count("O")==board.count("X") else "X"):
        raise ValueError("还没轮到该方，或棋局已结束。")
    new = board[:index]+(mark,)+board[index+1:]
    judge(new,config)
    return new


def decide_move(board, config=DEFAULT):
    if judge(board,config)[0] or board.count("O")!=board.count("X")+1:
        raise ValueError("当前不是 JARVIS 的回合。")
    if config != DEFAULT:
        return config.choose(board)
    free = rules.available(board)
    win = [i for i in free if rules.winner(board[:i]+("X",)+board[i+1:])=="X"]
    block = [i for i in free if rules.winner(board[:i]+("O",)+board[i+1:])=="O"]
    # Win or block a line, then prefer the centre, corners and finally edges.
    # No search beyond the next move, so a human can still win with a fork.
    index=(win or block or [i for i in (4,0,8,2,6,1,3,5,7) if i in free])[0]
    why = ("连成三子" if index in win else "封住你的连线" if index in block else
           "占据中心" if index==4 else "占据角位" if index%2==0 else "占据边位")
    return index,why


@dataclass
class Game:
    board: tuple | None = None
    moves: list = field(default_factory=list)
    pending: int | None = None
    config: Rules = DEFAULT

    def __post_init__(self):
        if self.board is None:
            self.board=self.config.empty

    @property
    def outcome(self):
        return judge(self.board,self.config)

    def human(self,i):
        new=put(self.board,i,"O",self.config)
        self.moves.append(i)
        self.board=new

    def suggest(self,i):
        put(self.board,i,"X",self.config)
        if self.pending is not None:
            raise ValueError("先核对上一手 X。")
        self.pending=i

    def confirm_x(self):
        new=put(self.board,self.pending,"X",self.config)
        self.moves.append(self.pending)
        self.board,self.pending=new,None

    def observe_reply(self,cells):
        """Validate the requested X and one subsequent human O in a single photo."""
        after=tuple(cells)
        judge(after,self.config)
        if self.pending is None or after[self.pending]!="X":
            raise ValueError("未看到指定位置的 X，请核对棋盘。")
        trial=Game(self.board,self.moves.copy(),self.pending,self.config)
        trial.confirm_x()
        trial.observe(after)
        self.board,self.moves,self.pending=trial.board,trial.moves,trial.pending

    def observe(self,cells):
        after=tuple(cells)
        judge(after,self.config)
        if self.outcome[0]:
            raise ValueError("本局已结束。")
        changed=[i for i in range(len(after)) if self.board[i]!=after[i]]
        if len(changed)!=1 or self.board[changed[0]]:
            raise ValueError("每次只新增一手，旧棋子要完整保留。")
        i=changed[0]
        if self.pending is not None:
            if self.pending!=i or after[i]!="X":
                raise ValueError(f"请检查 X 是否在 {self.pending+1} 号格。")
            self.confirm_x()
        elif after[i]=="O":
            self.human(i)
        else:
            raise ValueError("请先画一个闭合的 O。")
