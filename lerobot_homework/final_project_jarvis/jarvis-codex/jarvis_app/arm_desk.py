"""JARVIS conversation window. Offline by default, with a separate supervised mode."""
import argparse
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .agent import MAX_INPUT, PROJECT, MockProvider, ProviderError, RemoteProvider
from .arm_route import fresh
from .arm_session import Dialogue
from .deepseek_arm import DeepSeekArm
from .preflight import capture, save_report
from uuid import uuid4
from .arm_widgets import (AMBER, FONT, GREEN, INK, LINE, MUTED, PAPER, RED, WHITE,
                          HumanReview, JointReadings, Review, Setup, button, center, confirm_balls, label, panel)
from .balls import locate, read_png
from .camera import snapshot
from .hearing import AudioUnavailable, load_hearing
from .motion_plan import POSE_LABELS, load_profile
from .robot import Cancelled, RobotError, check_cancel


class ArmDesk:
    def __init__(self, root, provider, hearing, *, cell=None, profile=None):
        self.root = root
        self.provider = provider
        self.cell = cell
        self.hearing = hearing
        self.direct = isinstance(provider, DeepSeekArm)
        self.live = self.direct or cell is not None
        self.locked = False
        self.probe_port = None
        self.offline = None if self.live else Dialogue(provider, profile=profile)
        self.events = Queue()
        self.active = False
        self.closing = False
        self.cancel = None
        self.review = None
        self.shown = None
        self.joints = ()
        self.position = None if self.live else self.offline.context.position
        self.status = tk.StringVar(master=root, value="请先只读体检" if cell else
                                   "机械臂未连接" if self.direct else "离线就绪")
        self.command = tk.StringVar(master=root)
        self.example_buttons = []
        self._layout()
        self.command.trace_add("write",self._typing)
        root.bind("<Escape>",lambda _:self.stop())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self._say("JARVIS",("可以直接和 DeepSeek 对话。要控制机械臂，请先点右侧「连接机械臂」。"
                           "只有你核对方案并单独确认后，机械臂才会运动。" if self.direct else
                           "先点「只读体检」。第一次可记录原位，再试「底座正向一步」。" if cell else
                           "试试「先去左边，再去右边」。确认前可改成「第二步改成准备位」，完成后可说「原路返回」。"))
        self._controls()

        root.after_idle(self.entry.focus_set)
        self.timer = root.after(40,self.poll)

    @property
    def dialogue(self):
        return self.cell.dialogue if self.cell else self.offline

    @property
    def stopped(self):
        return self.cell.stopped if self.cell else self.locked if self.direct else self.offline.stopped

    def _layout(self):
        root = self.root
        mode = "实体机械臂 · 逐段确认" if self.cell else "模拟机械臂 · 不连接实体机械臂"
        if self.direct:
            mode = "DeepSeek  ·  机械臂控制"
        elif type(self.hearing.asr).__name__ == "VoskASR":
            mode += " · Vosk 中文"
        root.title("JARVIS 机械臂对话  /  " + mode)
        root.configure(bg=PAPER)
        root.columnconfigure(0,weight=6,uniform="col")
        root.columnconfigure(1,weight=5,uniform="col")
        root.rowconfigure(1,weight=1)
        top = tk.Frame(root,bg=INK,padx=17,pady=12)
        top.grid(row=0,column=0,columnspan=2,sticky="ew")
        label(top,"JARVIS",size=16,bold=True,bg=INK,color=WHITE).pack(side="left")
        label(top,mode,bg=INK,color="#ffc781" if self.cell else "#92e4ce",bold=True).pack(side="left",padx=17)
        self.stop_btn = button(top,"中止  Esc",self.stop,fill=RED,pad=15)
        self.stop_btn.pack(side="right")
        self.reset_btn = button(top,"解除停止",self.reset,fill=LINE,color=INK)
        self.reset_btn.pack(side="right",padx=9)
        if self.direct:
            self.key_btn = button(top,"更换密钥",self.change_key,fill=INK,color=WHITE)
            self.key_btn.pack(side="right")
        chat = panel(root)
        chat.grid(row=1,column=0,sticky="nsew",padx=(14,6),pady=(14,6))
        chat.columnconfigure(0,weight=1)
        chat.rowconfigure(1,weight=1)
        cap = tk.Frame(chat,bg=WHITE)
        cap.grid(row=0,column=0,sticky="ew",padx=16,pady=(13,7))
        label(cap,"指令与反馈",size=13,bold=True).pack(side="left")
        caption = "DeepSeek · 复杂口语发往云端" if self.provider.name=="deepseek" else "本地解析"
        label(cap,"文字发送给 DeepSeek" if self.direct else caption,color=MUTED,size=9).pack(side="right")
        history = tk.Frame(chat,bg=WHITE)
        history.grid(row=1,column=0,sticky="nsew",padx=(8,6),pady=(0,5))
        scroll = ttk.Scrollbar(history)
        self.transcript = box = tk.Text(history,wrap="word",width=25,height=5,bd=0,
                         state="disabled",bg=WHITE,fg=INK,font=(FONT,10),padx=9,pady=6,
                         highlightthickness=0,spacing2=3,yscrollcommand=scroll.set)
        scroll.configure(command=box.yview)
        scroll.pack(side="right",fill="y")
        box.pack(fill="both",expand=True)
        for tag,color in (("你",MUTED),("JARVIS",GREEN),("现场",AMBER),("提示",RED)):
            box.tag_configure(tag,foreground=color,font=(FONT,9,"bold"),spacing1=5,spacing3=2)
        box.tag_configure("content",spacing3=8)
        shortcuts = tk.Frame(chat,bg=WHITE)
        shortcuts.grid(row=2,column=0,sticky="ew",padx=14,pady=(2,8))
        for text in ("现在在哪", "底座正向一步", "原路返回"):
            b = button(shortcuts,text,lambda t=text:self._fill(t),fill=LINE,color=INK,pad=7)
            b.pack(side="left",padx=(0,6))
            self.example_buttons.append(b)
        composer = tk.Frame(chat,bg=WHITE)
        composer.grid(row=3,column=0,sticky="ew",padx=14)
        label(composer,"输入指令",bold=True,color=INK).pack(side="left",padx=(0,8))
        self.entry = tk.Entry(composer,textvariable=self.command,font=(FONT,12),
                              bg=WHITE,fg=INK,insertbackground=INK,relief="flat",
                              highlightthickness=2,highlightbackground=MUTED,highlightcolor=GREEN)
        self.entry.pack(side="left",fill="x",expand=True,ipady=7)
        box.bind("<ButtonRelease-1>",lambda _:self.entry.focus_set() if not box.tag_ranges("sel") else None)
        self.entry.bind("<Return>",lambda _:self.send())
        actions = tk.Frame(chat,bg=WHITE)
        actions.grid(row=4,column=0,sticky="ew",padx=14,pady=(9,15))
        self.send_btn = button(actions,"发送指令",self.send)
        self.send_btn.pack(side="right")
        self.voice_btn = button(actions,"语音识别",self.record,fill=GREEN,color=WHITE)
        self.voice_btn.pack(side="left")
        self.img_btn = button(actions,"彩球图片",self.image,fill=LINE,color=INK)
        self.img_btn.pack(side="left",padx=6)
        self.camera_btn = button(actions,"拍一张",self.photo,fill=LINE,color=INK,pad=7)
        self.camera_btn.pack(side="left")
        self.scene_label = label(chat,"",color=MUTED,size=9)
        self.scene_label.grid(row=5,column=0,sticky="ew",padx=14,pady=(0,8))

        right = tk.Frame(root,bg=PAPER)
        right.grid(row=1,column=1,sticky="nsew",padx=(6,14),pady=(14,6))
        right.columnconfigure(0,weight=1)
        right.rowconfigure(1,weight=1)
        telemetry = panel(right)
        telemetry.grid(row=0,column=0,sticky="ew",pady=(0,10))
        line = tk.Frame(telemetry,bg=WHITE)
        line.pack(fill="x",padx=12,pady=(10,7))
        self.head = label(line,"",size=11,bold=True)
        self.head.pack(side="left")
        if self.live:
            self.read_btn = button(line,"连接机械臂" if not self.cell else "只读体检",self.read,fill=AMBER)
            self.read_btn.pack(side="right")
            if self.direct:
                self.setup_btn = button(line,"设置",self.configure_arm,fill=LINE,color=INK,pad=6)
                self.setup_btn.pack(side="right",padx=5)
        else:
            self.load_btn = button(line,"导入工位",self.load,fill=LINE,color=INK)
            self.load_btn.pack(side="right")
        self.table = JointReadings(telemetry)
        self.table.pack(fill="x",padx=12,pady=(0,9))
        if self.live:
            row = tk.Frame(telemetry,bg=WHITE)
            row.pack(fill="x",padx=12,pady=(0,10))
            self.pose = ttk.Combobox(row,values=list(POSE_LABELS.values()),state="readonly",width=7)
            self.pose.current(0)
            self.pose.pack(side="left",ipady=4)
            self.teach_btn = button(row,"记录此工位",self.teach,fill=LINE,color=INK,pad=7)
            self.teach_btn.pack(side="left",padx=6)
            self.trial_btn = button(row,"验收点动",self.accept_trial,fill=LINE,color=INK,pad=7)
            self.trial_btn.pack(side="right")
        route = panel(right)
        route.grid(row=1,column=0,sticky="nsew")
        route.columnconfigure(0,weight=1)
        route.rowconfigure(1,weight=1)
        self.plan_label = label(route,"待核对方案",size=11,bold=True)
        self.plan_label.grid(row=0,column=0,sticky="ew",padx=13,pady=(11,5))
        self.details = tk.Text(route,wrap="word",height=3,width=22,font=(FONT,10),bg=PAPER,fg=INK,
                               padx=10,pady=6,bd=0,highlightthickness=0,spacing3=5)
        self.details.grid(row=1,column=0,sticky="nsew",padx=12)
        self._details("尚未生成方案。输入指令后，请核对工位和各关节变化。")
        bottom = tk.Frame(route,bg=WHITE)
        bottom.grid(row=2,column=0,sticky="ew",padx=12,pady=12)
        self.discard_btn = button(bottom,"取消方案",self.discard,fill=LINE,color=INK)
        self.discard_btn.pack(side="left")
        self.run_btn = button(bottom,"逐段核对…" if self.live else "确认模拟",self.execute,fill=AMBER if self.live else GREEN)
        self.run_btn.pack(side="right")
        bar = tk.Frame(root,bg=PAPER)
        bar.grid(row=2,column=0,columnspan=2,sticky="ew",padx=16,pady=(4,11))
        label(bar,"",textvariable=self.status,bg=PAPER,color=INK,bold=True,size=9).pack(side="left")
        note = "实机急停请独立断电  ·  动作前持续支撑" if self.live else "模拟位置仅在本窗口有效"
        label(bar,note,bg=PAPER,color=RED if self.cell else MUTED,size=9).pack(side="right")
        root.update_idletasks()
        w = min(max(960,root.winfo_reqwidth()),root.winfo_screenwidth()-30)
        h = min(max(590,root.winfo_reqheight()),root.winfo_screenheight()-80)
        root.minsize(w,h)
        center(root,max(1060,w),max(680,h))

    def _say(self,who,content):
        box = self.transcript
        box.configure(state="normal")
        box.insert("end",who+"\n",who)
        box.insert("end",content+"\n","content")
        if int(box.index("end-1c").split(".")[0])>500:
            box.delete("1.0","101.0")
        box.see("end")
        box.configure(state="disabled")

    def _details(self,msg):
        self.details.configure(state="normal")
        self.details.delete("1.0","end")
        self.details.insert("1.0",msg)
        self.details.configure(state="disabled")

    def _clear(self, msg="已清空待确认方案。"):
        self.shown = None
        self.plan_label.configure(text="待核对方案")
        self._details(msg)

    def _typing(self,*_):
        if self.command.get() and self.shown is not None:
            self._clear("正在修改指令。发送后请核对新方案。")
        self._controls()

    def _fill(self,text):
        self.command.set(text)
        self.entry.focus_set()
        self.entry.icursor("end")

    def _display(self,target=None):
        self.table.show(self.position,target,self.joints)
        pose = self.dialogue.context.identify(self.position) if self.position and self.dialogue else None
        where = POSE_LABELS.get(pose,"未匹配工位" if self.position else "等待读取")
        tag = f"{self.cell.port} · 体检" if self.cell else "未连接" if self.direct else "模拟"
        if self.probe_port and not self.cell:
            tag = f"{self.probe_port} · 只读"
            where = "运动锁定"
        if self.cell and not self.cell.ready and self.position:
            tag = "上次读数"
        self.head.configure(text=f"{tag}  /  {where}")
        colors = self.dialogue.context.colors if self.dialogue else ()
        self.scene_label.configure(text="图片从左到右  " + " · ".join(colors) if colors else
                                   "语音仅填入文字。图片在本机识别，取消选图可清除球色。")

    def _controls(self):
        def enable(widget,when):
            widget.configure(state="normal" if when else "disabled")
        idle = not self.active and not self.closing
        ready = idle and not self.stopped and (not self.live or bool(self.cell and self.cell.ready))
        chat = ready or (self.direct and idle and not self.stopped)
        enable(self.reset_btn,idle and self.stopped)
        enable(self.entry,chat)
        enable(self.send_btn,chat and self.command.get().strip())
        enable(self.voice_btn,chat and self.hearing.recorder and self.hearing.asr)
        enable(self.img_btn,ready)
        enable(self.camera_btn,ready)
        for btn in self.example_buttons:
            enable(btn,chat)
        if self.live:
            enable(self.read_btn,idle and not self.stopped)
            if self.direct:
                enable(self.key_btn,idle)
                enable(self.setup_btn,idle and not self.stopped and self.cell)
            enable(self.teach_btn,ready)
            enable(self.trial_btn,ready and self.cell.receipt)
            self.pose.configure(state="readonly" if ready else "disabled")
        else:
            enable(self.load_btn,ready)
        current = self.shown and self.dialogue.pending is self.shown
        enable(self.discard_btn,idle and self.dialogue and self.dialogue.pending)
        enable(self.run_btn,ready and current and not self.command.get().strip())
        self._display(self.shown.targets[0][1] if current else None)

    def _start(self,name,job):
        if self.active or self.closing:
            return
        self.active = True
        self.status.set(name)
        self.cancel = token = Event()
        self._controls()
        def worker():
            try:
                check_cancel(token)
                job(token)
            except Cancelled:
                self.events.put(("error","任务已中止。"))
            except (ValueError,AudioUnavailable,ProviderError,RobotError) as exc:
                self.events.put(("error",str(exc)))
            except (OSError,ImportError):
                self.events.put(("error","设备、驱动或记录文件不可用。请核对现场状态。"))
            except Exception:
                self.events.put(("error","任务异常退出。请核对现场状态和本地记录。"))
            finally:
                self.events.put(("done",None))
        # A worker doing release checks must not be killed when the Tk window closes.
        Thread(target=worker,daemon=False).start()

    def send(self):
        if self.active or self.stopped or self.closing or not (self.direct or self.dialogue):
            return
        text = self.command.get().strip()
        if not text or len(text)>MAX_INPUT:
            self.status.set(f"请输入 1–{MAX_INPUT} 个字符")
            return
        if self.direct and self.provider.sensitive(text):
            self.command.set("")
            self.discard()
            self.status.set("指令可能包含隐私信息，未发送。")
            return
        self.command.set("")
        self._say("你",text)
        self._clear("正在核对指令和当前位置…")
        def plan(token):
            if self.direct and not (self.cell and self.cell.ready):
                intent, draft = self.provider.plan(text,None,token), None
            else:
                intent, draft = self.dialogue.ask(text,token)
            check_cancel(token)
            self.events.put(("plan",(intent,draft)))
        self._start("正在请求 DeepSeek…" if self.direct else "正在规划",plan)

    def record(self):
        # Retain an unfinished question or edit context. Never retain authority
        # to run the old proposal while new speech is being reviewed.
        self._clear("语音仅填入文字，发送后重新核对。")
        def listen(token):
            text = self.hearing.recognize(None,token)
            check_cancel(token)
            if not text:
                raise AudioUnavailable("未识别到语音。")
            self.events.put(("voice",text))
        self._start("正在录音，识别后请核对文字",listen)

    def image(self):
        self.discard()
        self.dialogue.set_colors(())
        self._controls()
        path = filedialog.askopenfilename(parent=self.root,filetypes=[("彩球 PNG","*.png")])
        if not path:
            return
        try:
            raw = read_png(Path(path))
        except (OSError,ValueError):
            self._say("提示","请选择有效 PNG，最大 12 MiB、1200 万像素。")
            return
        self._observe(raw)

    def photo(self):
        if self.active or self.stopped or self.closing:
            return
        self.discard()
        self.dialogue.set_colors(())
        self._controls()
        index = simpledialog.askinteger("本地拍一张",
              "请输入相机编号（0–99）。点确定只读取一帧，随后关闭相机。图片不保存、不上传。",
              minvalue=0,maxvalue=99,parent=self.root)
        if index is None:
            return
        def take(token):
            raw = snapshot(index,token)
            check_cancel(token)
            self.events.put(("photo",raw))
        self._start("正在本机拍摄一张照片",take)

    def _observe(self,raw):
        try:
            image = tk.PhotoImage(master=self.root,data=raw,format="png")
            balls = locate(image)
        except ValueError as error:
            self._say("提示",str(error))
            return
        except tk.TclError:
            self._say("提示","无法读取照片，请检查图片或设备。")
            return
        if confirm_balls(self.root,image,balls) and not self.stopped:
            colors = tuple(b.color for b in balls)
            self.dialogue.set_colors(colors)
            self._say("JARVIS","已核对 " + " → ".join(colors) + "。可试「如果有红球就去左侧，否则不动」。")
        self._controls()

    def load(self):
        self.discard()
        path = filedialog.askopenfilename(parent=self.root,filetypes=[("工位表","*.json")])
        if not path:
            return
        try:
            self.offline = Dialogue(self.provider,profile=load_profile(Path(path)))
        except ValueError as error:
            self._say("提示",str(error))
            return
        self.position = self.offline.context.position
        self._say("JARVIS","已加载工位，从配置的原点重新模拟。")
        self._controls()

    def change_key(self):
        if not self.direct or self.active or self.closing:
            return
        self.discard()
        key = simpledialog.askstring("更换密钥","DeepSeek API Key",show="●",parent=self.root)
        if key is None:
            return
        try:
            provider = DeepSeekArm(key)
        except ProviderError as error:
            self._say("提示",str(error))
            return
        self.provider = provider
        if self.cell:
            self.cell.provider = provider
            if self.dialogue:
                self.dialogue.provider = provider
        self._say("JARVIS","已更换本次会话的密钥，下次发送时使用。")

    def configure_arm(self):
        if not self.direct or self.active or self.stopped or self.closing:
            return
        self.discard()
        win = tk.Toplevel(self.root)
        win.transient(self.root)
        def connected(cell):
            win.destroy()
            self.probe_port = None
            self.cell = cell
            self.read_btn.configure(text="只读体检")
            self.read()
        args = argparse.Namespace(port=None,ranges_file=None,profile=None,trial=None,
                                  records=PROJECT/"runtime"/"workcell")
        def probe(reader):
            win.destroy()
            self.cell = None
            self.probe_port = None
            self.position, self.joints = None, ()
            self.read_btn.configure(text="连接机械臂")
            self._clear("未提供关节限位文件，当前只读，不可运动。")
            def inspect(token):
                check_cancel(token)
                report = capture(reader)
                args.records.mkdir(parents=True,exist_ok=True)
                save_report(args.records / f"probe-{uuid4().hex}.json",report)
                check_cancel(token)
                if "error" in report:
                    raise ValueError(report["error"]["message"])
                self.events.put(("probe",report))
            self._start("正在读取机械臂状态",inspect)
        Setup(win,self.provider,args,connected,connect=True,on_probe=probe)
        win.grab_set()

    def read(self):
        if self.direct and not self.cell:
            return self.configure_arm()
        if self.active or not self.cell:
            return
        self._clear("体检后可提交新的指令。")
        self.position, self.joints = None, ()
        def inspect(token):
            report = self.cell.read(token)
            check_cancel(token)
            self.events.put(("inspection",report))
        self._start("正在只读体检",inspect)

    def teach(self):
        if self.active or not self.cell or not self.cell.ready:
            return
        self.discard()
        name = tuple(POSE_LABELS)[self.pose.current()]
        if not messagebox.askyesno("核对工位",f"将上次体检的 {list(self.position)} 记录为{POSE_LABELS[name]}？"
                                   "请确认位置未变、名称正确。",parent=self.root):
            return
        try:
            path = self.cell.teach(name)
            note = f"工位表已保存至 {path.name}。" if path else "还需记录另一个不同工位。"
            self._say("现场",f"已记录{POSE_LABELS[name]}。{note}")
        except (ValueError,RobotError) as error:
            self._say("提示",str(error))
        except OSError:
            self._say("提示","无法保存工位文件。")
        self._controls()

    def accept_trial(self):
        if self.active or not self.cell or not self.cell.ready or not self.cell.receipt:
            return
        self.discard()
        _,plan = self.cell.receipt
        if not messagebox.askyesno("现场验收",f"J{plan.joint} 从 {plan.start} 到 {plan.target} 步。"
                        "请确认实际动作、支撑、供电、扭矩释放和复检均正常。"
                        "验收后同一关节最多可申请每段 5 步。是否通过？",default="no",parent=self.root):
            return
        try:
            path = self.cell.accept_trial(plan.joint)
            self._say("现场",f"J{plan.joint} 点动验收已保存至 {path.name}。")
        except (ValueError,RobotError) as error:
            self._say("提示",str(error))
        except OSError:
            self._say("提示","无法保存验收记录。")
        self._controls()

    def _confirm(self, phrase, token):
        review = Review(phrase)
        self.events.put(("review",review))
        while not review.ready.wait(0.05):
            check_cancel(token)
        check_cancel(token)
        return review.approved

    def execute(self):
        if self.direct and not (self.cell and self.cell.ready):
            return
        if self.active or self.stopped or self.closing or self.command.get().strip():
            return
        draft = self.shown
        if draft is None or self.dialogue.pending is not draft:
            return
        self.shown = None
        self.plan_label.configure(text="本次方案")
        def work(token):
            if self.cell:
                path = self.cell.execute(draft,token,confirm=self._confirm,
                                         notify=lambda msg:self.events.put(("note",msg)))
                self.events.put(("receipt",path.name))
            else:
                position = self.offline.run_simulation(
                    draft,token,lambda p:self.events.put(("frame",p)))
                self.events.put(("simulation",position))
        self._start("等待现场逐段核对" if self.cell else "正在模拟",work)

    def discard(self):
        if self.active:
            return
        if self.dialogue:
            self.dialogue.discard()
        self._clear()
        self._controls()

    def stop(self):
        if self.cancel is not None:
            self.cancel.set()
        if self.cell:
            self.cell.stop()
        elif self.direct:
            self.locked = True
        else:
            self.offline.stop()
        if self.review and not self.review.finished:
            self.review.resolve(False)
        self._clear("已中止。不会继续执行剩余方案。")
        self.status.set("已锁定新动作" + ("，请核对支撑和扭矩释放" if self.cell else ""))
        self._controls()

    def reset(self):
        if self.active:
            return
        if self.cell:
            self.cell.reset()
        elif self.direct:
            self.locked = False
        else:
            self.offline.reset()
        self.status.set("请重新只读体检" if self.cell else "已解除停止")
        self._controls()

    def _handle(self,kind,data):
        if kind == "done":
            self.active = False
            self.cancel = None
            if self.review and self.review.finished:
                self.review = None
            if self.closing:
                self.root.destroy()
                return
            if self.stopped:
                self.status.set("已停止，请核对实际情况" if self.cell else "已锁定新动作")
            elif self.cell and not self.cell.ready:
                self.status.set("请重新只读体检")
            elif self.shown:
                self.status.set("请核对待执行方案" if self.cell else "请确认模拟或继续修改")
            elif self.direct and not self.cell:
                self.status.set("只读快照 · 未核对关节限位，运动锁定" if self.probe_port else "机械臂未连接")
            else:
                self.status.set("就绪")
            self._controls()
            if self.entry.cget("state") == "normal":
                self.entry.focus_set()
                self.entry.icursor("end")
            return
        if kind=="frame":
            self.position = data
            self._display()
            return
        if kind=="error":
            if self.direct and "HTTP 401" in data:
                data = "DeepSeek 未通过身份验证，请点「更换密钥」重新输入。"
            self._say("提示",data)
            if self.cell and not self.cell.ready:
                self.position,self.joints = None,()
                self._say("提示","现场状态待确认。请保持支撑，无法确认释放时使用独立断电装置。")
                if self.cell.last_file:
                    self._say("现场","本地记录 " + self.cell.last_file.name)
            self._clear("未能确认完成。请核对反馈后重新规划。")
            return
        if kind=="note":
            self._say("现场",data)
            return
        if self.cancel and self.cancel.is_set():
            if kind=="review":
                data.ready.set()
            return
        if kind=="review":
            self.review = HumanReview(self.root,data,self.stop)
        elif kind=="probe":
            self.probe_port = data["port"]
            self.joints = data["snapshot"]["joints"]
            self.position = tuple(j["position_steps"] for j in sorted(self.joints,key=lambda j:j["id"]))
            issues = "，".join(f"J{i['joint_id']} {i['code']}" for i in data["issues"])
            self._say("现场","已读取六个关节，读数见右侧。未核对关节限位，无法运动。"
                      + ("需要检查：" + issues if issues else ""))
        elif kind=="inspection":
            self.joints = data["snapshot"]["joints"]
            self.position = self.dialogue.context.position
            self._say("现场",f"六轴只读检查通过，电压 {data['voltage_min_v']:.1f}–{data['voltage_max_v']:.1f} V。"
                      "这是本次采样结果。")
            if self.cell.receipt and not self.stopped:
                self._say("现场","若刚才的一步点动已核对无误，可点「验收点动」。")
        elif kind=="photo":
            self._observe(data)
        elif kind=="voice":
            self.command.set(data)
            self._say("JARVIS","已填入识别文字。请核对目标、数字和正负方向后再发送。")
        elif kind=="plan":
            intent,draft = data
            if self.probe_port and not self.cell and intent.kind=="reply":
                self._say("现场","上次只读快照见右侧。要运动，请点「连接机械臂」补充关节限位文件。")
            if not (self.probe_port and intent.reason.startswith("请先点击「连接机械臂」")):
                self._say("JARVIS",intent.reason)
            if intent.kind=="stop":
                self.stop()
            elif draft:
                self.shown = draft if self.dialogue.pending is draft else None
                title = "待核对方案" if self.shown else "仅预览"
                self.plan_label.configure(text=f"{title}  ·  {len(draft.targets)} 段")
                self._details(draft.summary())
                self._say("JARVIS",intent.describe())
            else:
                self._clear("本次没有要执行的动作。")
        elif kind=="simulation":
            self.position = data
            self.plan_label.configure(text="本次模拟已完成")
            self._say("JARVIS",f"模拟完成。六轴为 {list(data)} 步。")
        elif kind=="receipt":
            self.position = self.dialogue.context.position
            self.joints = ()
            self.plan_label.configure(text="已回读到位 · 已释放")
            self._say("现场",f"本次动作已核对到位和扭矩释放。记录 {data}。下一次动作前请重新体检。")

    def poll(self):
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            self._handle(*event)
            if self.closing and not self.active:
                return
        if self.cell and self.cell.ready and not self.active:
            try:
                fresh(self.cell.last_report)
            except ValueError:
                self.dialogue.invalidate_read()
                self._clear("体检已超时。")
                self.status.set("请重新只读体检")
                self._controls()
        self.timer = self.root.after(40,self.poll)

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.active:
            self.stop()
            self.status.set("正在中止并等待当前工作结束，请勿强制关闭")
        else:
            self.root.after_cancel(self.timer)
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true",help="仅模拟，默认不连接硬件")
    mode.add_argument("--confirm",action="store_true",help="允许进入现场设置，实际动作仍须逐段人工确认")
    parser.add_argument("--deepseek",action="store_true",help="允许将需要云端解释的口语工位指令发给 DeepSeek")
    parser.add_argument("--port")
    parser.add_argument("--ranges-file",type=Path)
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--trial",type=Path)
    parser.add_argument("--records",type=Path,default=PROJECT/"runtime"/"workcell")
    args = parser.parse_args(argv)
    if not args.confirm and any(value is not None for value in (args.port,args.ranges_file,args.trial)):
        parser.error("串口、限位或试验记录只能在明确选择现场设置后使用。")
    if args.confirm and not sys.stdin.isatty():
        parser.error("现场模式需要本地交互终端。")
    try:
        provider = RemoteProvider("deepseek","deepseek-flash") if args.deepseek else MockProvider()
        hearing = load_hearing({})
        profile = load_profile(args.profile) if not args.confirm and args.profile else None
        root = tk.Tk()
        if args.confirm:
            Setup(root,provider,args,lambda cell:ArmDesk(root,provider,hearing,cell=cell))
        else:
            ArmDesk(root,provider,hearing,profile=profile)
        root.mainloop()
    except (ValueError,ProviderError,AudioUnavailable) as error:
        print(str(error),file=sys.stderr)
        return 2
    except (OSError,tk.TclError):
        print("无法初始化窗口或本地文件。",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
