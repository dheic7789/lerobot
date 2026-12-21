"""Local operator controls. No hardware calls, provider access or speech actions."""
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, ttk

from .arm_route import SAFETY_NOTICE
from .arm_types import JOINT_LABELS
from .workcell import Workcell


INK = "#142f42"
MUTED = "#4f6572"
PAPER = "#f2f5f7"
LINE = "#dce5eb"
WHITE = "#ffffff"
GREEN = "#00695f"
AMBER = "#984515"
RED = "#a52637"
FONT = "Microsoft YaHei UI"


def label(parent, text, *, color=INK, bg=WHITE, size=10, bold=False, **kwargs):
    return tk.Label(parent, text=text, bg=bg, fg=color,
                    font=(FONT,size,"bold" if bold else "normal"), anchor="w",
                    justify="left", padx=0, pady=0, **kwargs)


def button(parent, text, command, *, fill=GREEN, color=WHITE, pad=10):
    return tk.Button(parent, text=text, command=command, cursor="hand2",
                     bg=fill, fg=color, relief="flat", bd=0, padx=pad, pady=6,
                     font=(FONT,10,"bold"), activebackground=INK, activeforeground=WHITE,
                     disabledforeground="#8494a0" if fill == LINE else "#b1c3cb")


def panel(parent):
    return tk.Frame(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1)


def center(window, width, height):
    window.update_idletasks()
    w = min(width, window.winfo_screenwidth()-24)
    h = min(height, window.winfo_screenheight()-72)
    window.geometry(f"{w}x{h}+{max(0,(window.winfo_screenwidth()-w)//2)}+{max(0,(window.winfo_screenheight()-h)//2-20)}")


class JointReadings(tk.Frame):
    """Show register values, not an invented Cartesian pose or angle."""
    def __init__(self, parent):
        super().__init__(parent, bg=WHITE)
        self.rows = []
        for column, title in enumerate(("关节","当前步数","下一目标","电压","扭矩")):
            self.columnconfigure(column, weight=2 if not column else 1)
            label(self,title,size=9,bg=PAPER,color=MUTED).grid(row=0,column=column,sticky="ew",ipady=4,ipadx=2)
        for i, name in enumerate((*JOINT_LABELS,"夹爪"), 1):
            row = []
            for j, value in enumerate((f"J{i}  {name}","—","—","—","—")):
                item = label(self,value,size=9)
                item.grid(row=i,column=j,sticky="ew",ipady=3,ipadx=2)
                row.append(item)
            self.rows.append(row)

    def show(self, position, next_target=None, joints=()):
        info = {r["id"]:r for r in joints}
        for index, row in enumerate(self.rows):
            reading = info.get(index+1)
            current = position[index] if position else None
            target = next_target[index] if next_target else None
            row[1].configure(text=str(current) if current is not None else "—")
            row[2].configure(text=str(target) if target is not None and current != target else "—", fg=GREEN)
            row[3].configure(text=f"{reading['voltage_v']:.1f} V" if reading else "—")
            torque = reading["torque_register"] if reading else None
            row[4].configure(text=("关" if torque == 0 else "未关闭") if reading else "—",
                             fg=RED if torque else MUTED)


@dataclass
class Review:
    phrase: str
    ready: Event = field(default_factory=Event)
    approved: bool = False


class HumanReview:
    """A separate local text entry, never populated by the command or voice queue."""
    def __init__(self, root, review, stop):
        self.review = review
        self.stop = stop
        self.finished = False
        win = self.window = tk.Toplevel(root, bg=WHITE)
        win.title("逐段确认 · 实体机械臂")
        win.transient(root)
        win.resizable(False,False)
        body = tk.Frame(win, bg=WHITE, padx=22,pady=20)
        body.pack(fill="both",expand=True)
        label(body,"确认本段实体动作",size=15,bold=True,color=AMBER).pack(anchor="w")
        label(body,SAFETY_NOTICE+" 物理急停请用独立断电装置。",wraplength=485).pack(fill="x",pady=(12,8))
        label(body,"请核对关节、起点和目标。逐字输入下行确认文字。",color=MUTED).pack(fill="x")
        tk.Label(body,text=review.phrase,font=("Consolas",13,"bold"),bg=PAPER,fg=INK,padx=8,pady=9).pack(
            fill="x",pady=(10,7))
        self.value = tk.StringVar(master=win)
        self.entry = ttk.Entry(body,textvariable=self.value,font=("Consolas",12))
        self.entry.pack(fill="x",ipady=4)
        strip = tk.Frame(body,bg=WHITE)
        strip.pack(fill="x",pady=(18,0))
        button(strip,"中止任务  Esc",lambda:self.resolve(False),fill=RED).pack(side="left")
        self.accept = button(strip,"执行这一段",lambda:self.resolve(True),fill=AMBER)
        self.accept.pack(side="right")
        self.accept.configure(state="disabled")
        self.value.trace_add("write",self._validate)
        win.bind("<Escape>", lambda _:self.resolve(False))
        win.protocol("WM_DELETE_WINDOW",lambda:self.resolve(False))
        win.update_idletasks()
        center(win,max(540,win.winfo_reqwidth()),win.winfo_reqheight())
        win.grab_set()
        self.entry.focus_set()

    def _validate(self,*_):
        self.accept.configure(state="normal" if self.value.get()==self.review.phrase else "disabled")

    def resolve(self, accepted):
        if self.finished:
            return
        self.finished = True
        self.review.approved = accepted and self.value.get()==self.review.phrase
        self.window.grab_release()
        self.window.destroy()
        self.review.ready.set()
        if not self.review.approved:
            self.stop()


class Setup:
    """Explicit opt-in configuration. Selecting a file cannot open the COM port."""
    def __init__(self, root, provider, args, on_ready, *, connect=False, on_probe=None):
        self.root = root
        self.args = args
        self.provider = provider
        self.on_ready = on_ready
        self.on_probe = on_probe
        root.title("JARVIS · 现场设置")
        root.configure(bg=PAPER)
        self.body = body = tk.Frame(root,bg=WHITE,padx=26,pady=24)
        body.pack(fill="both",expand=True,padx=16,pady=16)
        body.columnconfigure(1,weight=1)
        label(body,"连接机械臂" if connect else "现场设置",size=17,bold=True,color=AMBER).grid(row=0,column=0,columnspan=3,sticky="w")
        label(body,"确认已支撑机械臂、清空运动空间并能独立断电。只读体检不会打开扭矩。"
              if connect else "进入窗口不会连接机械臂。请先核对当前装配、支撑和独立断电方式。",
              wraplength=500).grid(row=1,column=0,columnspan=3,sticky="ew",pady=(6,18))
        self.fields = {}
        for row,(key,caption) in enumerate((("port","机械臂串口"),("ranges_file","关节限位文件"),
                                            ("profile","工位表（可选）"),("trial","点动记录（可选）")),2):
            label(body,caption).grid(row=row,column=0,sticky="w",padx=(0,12))
            self.fields[key] = var = tk.StringVar(master=root,value=str(getattr(args,key) or ""))
            if key=="port" and connect:
                try:
                    from serial.tools.list_ports import comports
                    ports = [p.device for p in comports()]
                except (ImportError,OSError):
                    ports = []
                field = ttk.Combobox(body,textvariable=var,values=ports,width=33)
            else:
                field = ttk.Entry(body,textvariable=var,width=35)
            field.grid(row=row,column=1,sticky="ew",ipady=4,pady=7)
            if key!="port":
                button(body,"选择",lambda v=var:self._choose(v),fill=LINE,color=INK).grid(row=row,column=2,padx=(8,0))
        hint = ("只看状态：选串口即可，下面三项留空，机械臂运动保持锁定。\n" if on_probe else "")
        label(body,hint+"要控制运动：选择这台机械臂在当前装配下测得的 joint_ranges.json，里面是六个关节各自的最小和最大位置。后两项可留空。",
              color=MUTED,size=9,wraplength=505).grid(row=6,column=0,columnspan=3,sticky="w",pady=(10,4))
        self.error = label(body,"",color=RED,wraplength=510,height=2)
        self.error.grid(row=7,column=0,columnspan=3,sticky="ew",pady=4)
        button(body,"确认连接并只读体检" if connect else "进入现场窗口",self.submit,fill=AMBER).grid(row=8,column=0,columnspan=3,sticky="e")
        root.update_idletasks()
        center(root,max(620,root.winfo_reqwidth()),root.winfo_reqheight()+4)

    def _choose(self, field):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON 文件","*.json")])
        if path:
            field.set(path)

    def submit(self):
        data = {key:var.get().strip() for key,var in self.fields.items()}
        try:
            if not data["ranges_file"]:
                if not self.on_probe or data["profile"] or data["trial"]:
                    raise ValueError("请选择当前装配对应的关节限位文件 joint_ranges.json。")
                from .robot import RealRobot
                reader = RealRobot(data["port"])
                self.body.destroy()
                self.on_probe(reader)
                return
            cell = Workcell(self.provider, data["port"], Path(data["ranges_file"]), self.args.records,
                            profile=Path(data["profile"]) if data["profile"] else None,
                            trial=Path(data["trial"]) if data["trial"] else None)
        except ValueError as error:
            self.error.configure(text=str(error))
            return
        except OSError:
            self.error.configure(text="无法读取配置或创建本地记录目录。")
            return
        self.body.destroy()
        self.on_ready(cell)


def confirm_balls(parent,image,balls):
    """Keep an ephemeral preview in Tk only. Return a decision, never a pixel buffer."""
    win = tk.Toplevel(parent,bg=WHITE)
    win.transient(parent)
    win.title("本机核对 · 球色与顺序")
    body = tk.Frame(win,bg=WHITE,padx=16,pady=14)
    body.pack(fill="both",expand=True)
    step = max(1,(image.width()+659)//660,(image.height()+379)//380)
    preview = image.subsample(step,step)
    canvas = tk.Canvas(body,width=preview.width(),height=preview.height(),highlightthickness=0,bg=PAPER)
    canvas.pack(pady=(0,10))
    canvas.create_image(0,0,image=preview,anchor="nw")
    colors = {"红":"#c02c31","绿":"#07835e","蓝":"#1650a2"}
    for index,ball in enumerate(balls,1):
        x1,y1,x2,y2 = [v//step for v in ball.box]
        color = colors[ball.color]
        canvas.create_rectangle(x1,y1,x2,y2,outline=color,width=2)
        canvas.create_rectangle(x1,y1,x1+19,y1+18,fill=color,outline=color)
        canvas.create_text(x1+10,y1+9,text=str(index),fill=WHITE,font=(FONT,9,"bold"))
    label(body,"从左到右   " + " → ".join(b.color for b in balls),bold=True,wraplength=630).pack(anchor="w")
    label(body,"请核对数量、颜色和顺序。相片不保存，仅本次观察使用。",color=MUTED,size=9).pack(
        anchor="w",pady=(4,10))
    accepted = False
    def accept():
        nonlocal accepted
        accepted = True
        win.destroy()
    button(body,"重选或取消",win.destroy,fill=LINE,color=INK).pack(side="left")
    button(body,"球色一致",accept).pack(side="right")
    win.bind("<Escape>",lambda _:win.destroy())
    win.update_idletasks()
    center(win,win.winfo_reqwidth(),win.winfo_reqheight())
    win.grab_set()
    parent.wait_window(win)
    return accepted
