"""One chess desk with a live wrist preview and opt-in supervised arm work."""
from datetime import datetime
from pathlib import Path
from time import monotonic
import json
from queue import Queue, Empty
from threading import Thread, Event
import tkinter as tk

from .agent import PROJECT
from .arm_widgets import center, FONT
from .chess_music import (Game, FrameReading, GridReading, PaperReading, ending, decide_move, judge,
                          read_wrist, find_piano, pixel_plan, melody_pixels)
from .concert import perform
from .robot import Cancelled, RobotError
from .piece_colors import COLORS, Choice, AmbiguousColors, apply_choice, listen_choice, parse_setup
from .let_me_win import Mercy, is_mercy_request, choose_with_mercy, listen_mercy
from .connect_k import DEFAULT, MAX_SIZE, Settings


INK="#132944"
BLUE="#255BC6"
RED="#D4473A"
WHITE="#FFFFFF"
MUTE="#51657D"
SOFT="#E6EDFA"
GOLD="#FCEAC1"


class ChessDesk:
    def __init__(self, root, view=None, rig=None, fixed_rig=None, plane_rig=None, plane_calibrate=None, piece_demo=False):
        self.root = root
        self.view = view
        self.rig=rig
        self.fixed_rig=fixed_rig
        self.plane_rig=plane_rig
        self.plane_calibrate=plane_calibrate
        self.plane_panel=None
        self.piece_demo=piece_demo
        self.color_mode=piece_demo or bool(plane_rig and plane_rig[2]=="piece_round")
        self.colors=Choice()
        self.mercy=Mercy()
        self.mercy_note=""
        self.arm_mercy=Event()   # 真机模式：按钮设置的求饶标志，Round 在下一手读取
        self.config=DEFAULT
        self.next_color=""
        self.before_listening=""
        self.sweep_enabled=False
        self.physical_ending=None
        self.piano_switch=None
        self.listening=False
        self.color_error=False
        self.color_widgets=[]
        self._canvas_transform=None
        self.has_arm=bool(rig or fixed_rig or plane_rig)
        self.observe_stop=None
        self.observe_cleanup=None
        self.request=None
        self.busy = False
        self.closing = False
        self.q = Queue()
        self.cancel = Event()
        self.scoreboard = {"X": 0, "O": 0, "draw": 0}
        self.microphone=tk.BooleanVar(root,value=False)
        self.used_mic=False
        root.title("JARVIS · 井字棋")
        root.configure(bg=WHITE)
        root.minsize(360, 455)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", self.stop)
        root.bind("<Control-Return>", self.take)
        root.bind("<Control-p>", self.locate_keys)
        if view:
            root.minsize(920 if plane_calibrate else 820, 640 if plane_calibrate else 520)
            camera=tk.Frame(root,bg=INK)
            camera.pack(side="left",fill="both",expand=True)
            bar=tk.Frame(camera,bg=INK)
            bar.pack(fill="x",padx=16,pady=10)
            tk.Label(bar,text="腕部相机",font=(FONT,13,"bold"),anchor="w",
                     bg=INK,fg=WHITE).pack(side="left")
            self.overlay=tk.BooleanVar(root,value=not self.has_arm and not self.plane_calibrate)
            self.view.overlay=self.overlay.get()
            if not self.plane_calibrate and not self.color_mode:
                tk.Checkbutton(bar,text="摆纸预览",variable=self.overlay,
                               command=self.toggle_overlay,selectcolor=BLUE,bg=INK,fg=WHITE,
                               activebackground=INK,activeforeground=WHITE,
                               font=(FONT,11)).pack(side="right")
            self.save_hint=""
            self.save_until=0
            self.pending_grid=0
            if not self.has_arm and not self.plane_calibrate:
                tk.Button(bar,text="记录格心",command=self.save_grid,bg=SOFT,fg=INK,
                          font=(FONT,10),bd=0,padx=8,pady=3).pack(side="right",padx=8)
            self.legend=tk.Label(camera,bg=INK,fg=WHITE,font=(FONT,10),height=2)
            self.legend.pack(side="bottom",fill="x",pady=6)
            if self.plane_calibrate:
                self.canvas=tk.Canvas(camera,bg=INK,highlightthickness=0)
                self.canvas.pack(fill="both",expand=True)
                self.canvas.bind("<ButtonPress-1>", lambda e: self._canvas_event("press", e))
                self.canvas.bind("<B1-Motion>", lambda e: self._canvas_event("drag", e))
                self.canvas.bind("<ButtonRelease-1>", lambda e: self._canvas_event("release", e))
                self.picture=self.canvas
            else:
                self.canvas=None
                self.picture=tk.Label(camera,bg=INK,fg=WHITE,text="正在连接外接相机…",wraplength=340)
                self.picture.pack(fill="both",expand=True)
            self.view_seq=0
            self.view_timer=root.after(60,self.show_camera)
        panel=tk.Frame(root,bg=WHITE,width=410)
        panel.pack(side="right",fill="both",expand=not view)
        if view:
            panel.pack_propagate(False)
        top = tk.Frame(panel, bg=WHITE)
        top.pack(fill="x", padx=24, pady=(19, 8))
        is_piece_plane = piece_demo or bool(plane_rig and str(plane_rig[2]).startswith("piece_"))
        ai_caption = "JARVIS  ●" if is_piece_plane else ("JARVIS  —" if (fixed_rig or plane_rig) else "JARVIS  ×")
        self.players=[]
        self.p2_picker=None
        self.p2_cell=None
        for caption, side, color in (("○  你", "left", RED), (ai_caption, "right", BLUE)):
            player=tk.Label(top, text=caption, bg=WHITE, fg=color,font=(FONT, 13, "bold"))
            player.pack(side=side)
            self.players.append(player)
        if self.color_mode:
            self.build_colors(panel)
        elif plane_rig and str(plane_rig[2]).startswith("piece_cell"):
            self.build_p2_picker(top)
        self.turn = tk.Label(panel, bg=WHITE, fg=INK, font=(FONT, 18, "bold"))
        self.turn.pack(pady=(4, 8))
        foot = tk.Frame(panel, bg=WHITE)
        foot.pack(side="bottom", fill="x", padx=18, pady=(6, 14))
        self.note = tk.Label(foot, bg=WHITE, fg=MUTE, font=(FONT, 10),
                             wraplength=355 if view else 405, justify="center")
        self.note.pack()
        self.mic=tk.Checkbutton(foot,text="终局用麦克风听音",variable=self.microphone,
                                bg=WHITE,fg=MUTE,activebackground=WHITE,font=(FONT,10))
        self.mic.pack()
        self.locator=tk.Button(foot,text="相机找琴",command=self.locate_keys,bg=WHITE,fg=BLUE,
                               font=(FONT,10),bd=0,relief="flat",cursor="hand2")
        self.locator.pack()
        # 让棋：对局中玩家求饶，JARVIS 这一手放弃最佳封堵（每局一次）
        self.mercy_btn=tk.Button(foot,text="🥺 让我一步",command=self.ask_mercy,bg=WHITE,fg=INK,
                                 font=(FONT,10),bd=0,relief="flat",cursor="hand2")
        self.mercy_btn.pack()
        if piece_demo:
            self.mic.pack_forget()
            self.locator.pack_forget()
            root.title("JARVIS · 彩色连珠棋试玩 · 不连接机械臂或相机")
        if view:
            self.scan=tk.Button(foot,text="读取棋盘",command=self.take,bg=BLUE,fg=WHITE,
                                font=(FONT,11,"bold"),relief="flat",bd=0,padx=26,pady=7,cursor="hand2")
            self.scan.pack()
        if self.has_arm:
            self.mic.pack_forget()
            self.locator.pack_forget()
            self.halt=tk.Button(foot,text="停止并释放   Esc",command=self.stop,bg=WHITE,fg=RED,
                                font=(FONT,11,"bold"),relief="flat")
            self.halt.pack()
        self.again = tk.Button(foot, text="再来一局", command=self._new, bg=INK,
                               fg=WHITE, relief="flat", bd=0, cursor="hand2",
                               padx=20, pady=7, font=(FONT, 11, "bold"))
        self.board = tk.Canvas(panel, bg=WHITE, highlightthickness=0, width=320, height=320)
        self.board.pack(fill="both", expand=True, padx=18, pady=4)
        self.board.bind("<Configure>", lambda _: self.draw())
        self.board.bind("<Button-1>", self.click)
        if self.plane_calibrate:
            from .plane_teach import PlaneCalibratePanel
            self.mic.pack_forget()
            self.locator.pack_forget()
            if view:
                self.scan.pack_forget()
            self.board.pack_forget()
            cal_host=tk.Frame(panel,bg=WHITE)
            cal_host.pack(fill="both",expand=True,padx=10,pady=4)
            rig_path,port=self.plane_calibrate
            self.plane_panel=PlaneCalibratePanel(cal_host,self,rig_path,port)
        self._new()
        center(root, 1180 if (view and plane_calibrate) else (1160 if view else 540 if piece_demo else 480),
               730 if self.color_mode else 680 if plane_calibrate else 620)
        self.timer = root.after(30, self.poll)

    def build_p2_picker(self, top):
        from tkinter import ttk
        from .plane_desk import p2_settings
        from .plane_map import load_visual_plane
        path, _, mode = self.plane_rig[:3]
        book = load_visual_plane(path)
        default, _ = p2_settings(path, mode)
        names = [c for c in COLORS if c in book.piece_palette]
        if not default.robot:
            names.insert(0, "原标定色")
        self.players[0].configure(text="取子颜色", fg=INK)
        self.p2_picker = ttk.Combobox(top, values=names, width=9, state="readonly")
        self.p2_picker.pack(side="left", padx=8)
        self.p2_picker.set(default.robot or "原标定色")
        self.colors = default
        self.p2_picker.bind("<<ComboboxSelected>>", self.select_p2_color)
        if mode=="piece_cell":
            row=tk.Frame(top.master,bg=WHITE)
            row.pack(fill="x",padx=24,pady=(0,6))
            tk.Label(row,text="目标格",bg=WHITE,fg=INK,font=(FONT,11)).pack(side="left")
            names=["自动（优先第 5 格）"] + [
                f"第 {i+1} 格（{name}）" for i,name in enumerate(
                    ("左上","上中","右上","左中","中心","右中","左下","下中","右下"))]
            self.p2_cell=ttk.Combobox(row,values=names,state="readonly",width=21)
            self.p2_cell.current(0)
            self.p2_cell.pack(side="left",padx=10)
            self.p2_cell.bind("<<ComboboxSelected>>", self.select_p2_cell)

    def select_p2_cell(self, event):
        if self.busy or self.finished:
            return
        cell=self.p2_cell.current()
        if 0 <= cell <= 9:
            mode=f"piece_cell{cell}" if cell else "piece_cell"
            self.plane_rig=(*self.plane_rig[:2],mode,*self.plane_rig[3:])
            self.refresh()

    def select_p2_color(self, event):
        if self.busy or self.finished:
            return
        name = self.p2_picker.get()
        self.colors = Choice(robot="" if name=="原标定色" else name)
        self.refresh()

    def build_colors(self, panel):
        from tkinter import ttk
        controls=tk.Frame(panel,bg=SOFT,pady=6)
        controls.pack(fill="x",padx=16,pady=(0,5))
        tk.Label(controls,text="棋盘",bg=SOFT,fg=INK,font=(FONT,10)).pack(side="left",padx=8)
        self.size_box=ttk.Combobox(controls,width=7,state="readonly",
                                   values=[f"{n} × {n}" for n in range(2,MAX_SIZE+1)])
        self.size_box.pack(side="left")
        tk.Label(controls,text="连胜",bg=SOFT,fg=INK,font=(FONT,10)).pack(side="left",padx=8)
        self.win_box=ttk.Combobox(controls,width=4,state="readonly")
        self.win_box.pack(side="left")
        self.size_box.bind("<<ComboboxSelected>>",lambda _:self.change_rule(n=self.size_box.current()+2))
        self.win_box.bind("<<ComboboxSelected>>",lambda _:self.change_rule(k=self.win_box.current()+2))
        tk.Label(controls,text="子成线",bg=SOFT,fg=INK,font=(FONT,10)).pack(side="left",padx=6)
        row=tk.Frame(panel,bg=WHITE)
        row.pack(fill="x",padx=16,pady=4)
        self.color_text=tk.StringVar(value="")
        self.color_entry=tk.Entry(row,textvariable=self.color_text,width=16,font=(FONT,10))
        self.color_entry.pack(side="left",fill="x",expand=True,ipady=4)
        self.color_entry.bind("<Return>",lambda _:self.apply_text())
        self.color_widgets.append(self.color_entry)
        for caption, action in (("应用",self.apply_text),("语音设置",self.listen),("点选",self.pick_colors),("重置",self.reset_colors)):
            btn=tk.Button(row,text=caption,command=action,bg=BLUE if action==self.listen else SOFT,
                          fg=WHITE if action==self.listen else INK,bd=0,padx=6,pady=4,font=(FONT,10))
            btn.pack(side="left",padx=(4,0))
            self.color_widgets.append(btn)
        self.sweep_var=tk.BooleanVar(value=True)
        if not self.piece_demo:
            sweep=tk.Checkbutton(panel,text="JARVIS 胜出后空爪划线（单独确认）",
                                 variable=self.sweep_var,bg=WHITE,fg=INK,font=(FONT,10))
            sweep.pack()
            self.color_widgets.append(sweep)
            from .plane_map import load_visual_plane
            pref=load_visual_plane(self.plane_rig[0]).piano_ref
            ready=bool(pref and pref.left.key==1 and pref.right.key==8)
            self.piano_switch=tk.BooleanVar(value=ready)
            if ready:
                switch=tk.Checkbutton(panel,text="终局用机械臂弹琴（取消勾选用电脑钢琴）",
                                      variable=self.piano_switch,bg=WHITE,fg=INK,font=(FONT,10))
                switch.pack()
                self.color_widgets.append(switch)
            else:
                tk.Label(panel,text="终局用电脑钢琴 · 实体琴需在 P1 标定 1、8 键",
                         bg=WHITE,fg=INK,font=(FONT,10)).pack()
        self.color_hint=tk.Label(panel,bg=WHITE,fg=MUTE,font=(FONT,10),wraplength=350)
        self.color_hint.pack()
        self.next_row=tk.Frame(panel,bg=WHITE)
        self.next_row.pack(fill="x",padx=18)
        self.next_buttons={}

    def pick_colors(self):
        if self.busy or self.finished or self.game.moves:
            return
        win=tk.Toplevel(self.root)
        win.title("选择双方棋子")
        win.configure(bg=WHITE,padx=18,pady=14)
        win.transient(self.root)
        teams=[list(self.colors.human_colors),list(self.colors.robot_colors)]
        buttons={}
        status=tk.Label(win,bg=WHITE,fg=MUTE,font=(FONT,10),wraplength=410)
        def update():
            for (side,c),btn in buttons.items():
                selected=c in teams[side]
                btn.configure(bg=COLORS[c] if selected else SOFT,fg=WHITE if selected else INK,
                              text=(str(teams[side].index(c)+1)+" " if selected else "")+c)
            status.configure(text="点击可选中或取消。选择另一方已有的颜色会将它移到本方。",fg=MUTE)
        def toggle(side,c):
            if c in teams[side]:
                teams[side].remove(c)
            else:
                if c in teams[1-side]:
                    teams[1-side].remove(c)
                teams[side].append(c)
            update()
        def save():
            try:
                if not all(teams):
                    raise ValueError("请为双方各选至少一种颜色")
                self.set_colors(Choice.teams(*teams))
            except (OSError, ValueError) as exc:
                status.configure(text=str(exc),fg=RED)
                return
            win.destroy()
            self.refresh()
        for side,title in enumerate(("你  ○","JARVIS  ●  ·  按选择顺序轮换")):
            tk.Label(win,text=title,font=(FONT,12,"bold"),bg=WHITE,fg=INK).pack(anchor="w",pady=6)
            grid=tk.Frame(win,bg=WHITE)
            grid.pack()
            for i,c in enumerate(COLORS):
                btn=tk.Button(grid,width=7,bd=0,pady=6,font=(FONT,11),command=lambda s=side,n=c:toggle(s,n))
                btn.grid(row=i//5,column=i%5,padx=2,pady=2)
                buttons[side,c]=btn
        status.pack(pady=10)
        tk.Button(win,text="应用配色",bg=BLUE,fg=WHITE,bd=0,padx=20,pady=6,
                  font=(FONT,11),command=save).pack()
        update()
        win.bind("<Escape>",lambda _:win.destroy())
        win.grab_set()

    def apply_setup(self,command):
        if self.finished or self.busy or self.game.moves:
            return
        if isinstance(command,Choice):
            command=Settings(colors=command)
        config=command.resolve(self.config)
        # 先完整检查同一句中的双方色样和规则，再一起生效。
        if command.colors:
            self.set_colors(self.colors.update(command.colors))
        if config!=self.config:
            self.config=config
            self.game=Game(config=config)
            self.cell_colors={}
            self.stroke_started=None
        self.color_text.set("")
        self.color_error=False
        self.message=config.label+"。"+("请核对双方颜色。" if command.colors else "")

    def change_rule(self, **changes):
        self.apply_setup(Settings(**changes))
        self.refresh()

    def reset_colors(self):
        if self.busy or self.finished or self.game.moves:
            return
        self.config=DEFAULT
        self.game=Game(config=DEFAULT)
        self.colors=Choice()
        self.cell_colors={}
        self.next_color=""
        self.color_text.set("")
        self.color_error=False
        self.message=""
        self.refresh()

    def apply_text(self):
        if self.busy or self.finished or self.game.moves:
            return
        try:
            self.apply_setup(parse_setup(self.color_text.get()))
        except AmbiguousColors:
            self.color_text.set("")
        except (ValueError,OSError) as exc:
            self.message=str(exc)
            self.color_error=True
        self.refresh()

    def set_colors(self, choice):
        if self.plane_rig:
            from .plane_map import load_visual_plane
            apply_choice(load_visual_plane(self.plane_rig[0]),choice)
        self.colors=choice
        self.next_color=""
        self.color_error=False
        self.color_text.set("")
        self.message="已更新配色。可用「点选」修改任意一方。"

    def listen(self):
        if self.busy or self.finished or self.game.moves:
            return
        self.listening=True
        self.before_listening=self.message
        self.message="可一起说棋盘、连胜条件和配色。Esc 取消。"
        self.start("colors",listen_choice)

    def ask_mercy(self):
        """玩家求饶。试玩模式：直接生效并听一句话；真机模式：只设标志，由 Round 在下一手读取。"""
        if self.finished or self.game.outcome[0]:
            return
        if self.has_arm:
            # 真机对局中 busy 恒为 True，这里不能用它拦按钮
            if self.arm_mercy.is_set():
                return
            self.arm_mercy.set()
            self.message="已求饶：JARVIS 下一手会让我。"
            self.refresh()
            return
        if self.busy:
            return
        ok,text=self.mercy.request(len(self.game.moves))
        if not ok:
            self.message=text
            self.refresh()
            return
        self.listening=True
        self.before_listening=self.message
        self.message="正在听… 说出「可不可以让我一步」"
        self.start("mercy",listen_mercy)
        self.refresh()

    def _mercy_result(self, heard):
        self.listening=self.busy=False
        heard_text=(heard or "").strip()
        if self.cancel.is_set():
            self.message="已取消录音，但求饶已生效：这一手让你。"
        elif heard_text and not is_mercy_request(heard_text):
            self.message=f"听到「{heard_text[:12]}」，求饶已生效：这一手让你。"
        else:
            self.message="好吧，这一手让你一步。"
        self.refresh()

    def refresh_colors(self):
        available=not (self.busy or self.finished or self.game.moves)
        self.size_box.current(self.config.n-2)
        self.win_box.configure(values=list(range(2,self.config.n+1)))
        self.win_box.current(self.config.k-2)
        for box in (self.size_box,self.win_box):
            box.configure(state="readonly" if available else "disabled")
        for widget in self.color_widgets:
            widget.configure(state="normal" if available else "disabled")
        team,player=self.colors.robot_colors,self.colors.human_colors
        if self.piece_demo:
            team=team or (next(c for c in ("蓝","绿",*COLORS) if c not in player),)
            player=player or (next(c for c in COLORS if c not in team),)
        self.human_ink=COLORS[player[0]] if player else MUTE
        self.robot_ink=COLORS[team[0]] if team else INK
        for i,(names,caption,ink) in enumerate(((player,"○  你",self.human_ink),(team,"JARVIS  ●",self.robot_ink))):
            label="、".join(names) or ("异色" if not i and team else "原设置")
            self.players[i].configure(text=caption+" · "+label,fg=ink,wraplength=168 if self.has_arm else 205,
                                      font=(FONT,11 if len(names)>2 else 13,"bold"))
        if self.piece_demo:
            self.refresh_next_color(player)
        if self.listening:
            self.color_hint.configure(text="正在听… 例如「五乘五，四子连胜」",fg=BLUE)
        elif self.color_error:
            self.color_hint.configure(text=("设置未变，可重试或直接落子" if self.piece_demo
                                            else "设置未变，请重新指定或重置"),fg=RED)
        else:
            self.color_hint.configure(text=self.config.label if not available else "试说「五乘五，四子连胜，我用红黄，你用蓝绿」",fg=MUTE)

    def refresh_next_color(self, player):
        options=player if len(player)>1 and not self.game.outcome[0] else ()
        if tuple(self.next_buttons)!=options:
            for child in self.next_row.winfo_children():
                child.destroy()
            self.next_buttons={}
            if options:
                tk.Label(self.next_row,text="这手用",bg=WHITE,fg=MUTE,font=(FONT,10)).grid(row=0,column=0)
                for i,c in enumerate(options):
                    btn=tk.Button(self.next_row,font=(FONT,10),bd=0,pady=3,width=5,
                                  command=lambda name=c:self.choose_next(name))
                    btn.grid(row=i//5,column=i%5+1,padx=2,pady=1)
                    self.next_buttons[c]=btn
        if options and not self.next_color:
            self.next_color=options[self.game.board.count("O")%len(options)]
        for c,btn in self.next_buttons.items():
            selected=c==self.next_color
            btn.configure(text=("✓ " if selected else "")+c,bg=COLORS[c] if selected else SOFT,
                          fg=WHITE if selected else COLORS[c],state="disabled" if self.busy else "normal")

    def choose_next(self, name):
        if not self.busy and name in self.next_buttons:
            self.next_color=name
            self.refresh_colors()

    def save_grid(self):
        if not self.view.overlay:
            self.overlay.set(True)
            self.toggle_overlay()
        self.pending_grid=monotonic()+4
        self.try_grid()

    def try_grid(self):
        observation=self.view.observation()
        self.save_until=monotonic()+3
        if monotonic() >= self.pending_grid or not self.view.overlay or self.view.error:
            self.pending_grid=0
            self.save_hint="取景未稳定，未记录"
            return
        self.save_hint="等待绿框自动记录 · 最多 4 秒"
        if observation:
            self.pending_grid=0
            folder=PROJECT/"runtime"/"chess-camera"
            path=folder/datetime.now().strftime("grid-pixels-%Y%m%d-%H%M%S-%f.json")
            try:
                folder.mkdir(exist_ok=True,parents=True)
                with path.open("x",encoding="utf8") as file:
                    json.dump(observation,file,indent=2,allow_nan=False)
                self.save_hint="已记录格心和短横像素 · 未保存照片或关节姿态"
            except OSError:
                self.save_hint="写入失败，请检查相机记录目录"

    def toggle_overlay(self):
        self.view.overlay=self.overlay.get()
        self.pending_grid=0
        self.view_seq=0

    def _canvas_event(self, action, event):
        if not (self.plane_calibrate and self.plane_panel and self._canvas_transform):
            return
        if action == "press":
            self.plane_panel.on_canvas_press(event.x, event.y, self._canvas_transform)
        elif action == "drag":
            self.plane_panel.on_canvas_drag(event.x, event.y, self._canvas_transform)
        elif action == "release":
            self.plane_panel.on_canvas_release(event.x, event.y, self._canvas_transform)

    def force_canvas_redraw(self):
        if not (self.plane_calibrate and self.plane_panel and self.view and self.canvas):
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(w, h) <= 10:
            return
        import cv2
        from .plane_teach import compute_canvas_transform
        frame = self.plane_panel.frozen_frame
        if frame is None:
            with self.view.ready:
                if self.view.frame is None:
                    return
                self.view_seq = self.view.seq
                frame = self.view.frame.copy()
        ih, iw = frame.shape[:2]
        scale, ox, oy, _, _ = compute_canvas_transform(w - 6, h - 6, iw, ih)
        ox_i = int(round(ox + 3.0))
        oy_i = int(round(oy + 3.0))
        transform = (scale, float(ox_i), float(oy_i), iw, ih)
        self._canvas_transform = transform
        dw = max(1, int(round(iw * scale)))
        dh = max(1, int(round(ih * scale)))
        small = cv2.resize(frame, (dw, dh))
        ppm = cv2.imencode(".ppm", small)[1].tobytes()
        self.live_photo = tk.PhotoImage(data=ppm, format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(ox_i, oy_i, anchor="nw", image=self.live_photo)
        self.plane_panel.draw_overlay(self.canvas, transform)
        mode_note = "已冻结观察帧（点击/框选有效）" if self.plane_panel.frozen_frame is not None else "实时预览（建议先点「冻结观察帧」）"
        self.legend.configure(text=mode_note)

    def show_camera(self):
        if self.closing:
            return
        if self.plane_calibrate and self.plane_panel and self.canvas:
            if self.view.error or (self.view_seq and monotonic()-self.view.stamp>1):
                self.legend.configure(text=self.view.error or "相机已断开")
            else:
                self.force_canvas_redraw()
            self.view_timer=self.root.after(60,self.show_camera)
            return
        w,h=self.picture.winfo_width(),self.picture.winfo_height()
        if self.view.error or (self.view_seq and monotonic()-self.view.stamp>1):
            self.legend.configure(text="")
            self.picture.configure(image="",text=self.view.error or "相机已断开")
            if self.busy:
                if self.has_arm:
                    self.stop()
                elif self.observe_stop:
                    self.observe_stop()
        elif min(w,h)>10:
            self.view_seq,ppm=self.view.preview(self.view_seq,(w-6,h-6))
            if ppm:
                self.live_photo=tk.PhotoImage(data=ppm,format="PPM")
                self.picture.configure(image=self.live_photo,text="")
                if self.pending_grid:
                    self.try_grid()
                caption=self.save_hint if monotonic()<self.save_until else "白点为格心 · 短横为格宽的 ¼ · 仅预览"
                self.legend.configure(text=(caption+"\n"+self.view.overlay_note) if self.view.overlay else "")
        self.view_timer=self.root.after(60,self.show_camera)

    def _new(self):
        if self.busy:
            return
        self.game = Game(config=self.config)
        self.cell_colors={}
        self.next_color=""
        self.stroke_started=None
        self.paper = False
        self.last = None
        self.heard = ()
        self.keyboard=None
        self.centers=None
        self.x_targets=[]
        self.mercy.reset()
        self.mercy_note=""
        self.used_mic=False
        self.message = ""
        self.arm_status="等待开始"
        self.finished=False
        self.again.pack_forget()
        self.refresh()

    def want_ai(self):
        g = self.game
        return not g.outcome[0] and g.pending is None and g.board.count("O") > g.board.count("X")

    def _rig_trial(self):
        if self.plane_rig:
            mode=self.plane_rig[2]
            return None if mode in ("round","piece_round") else mode
        if self.fixed_rig:
            mode=self.fixed_rig[2]
            return None if mode=="round" else mode
        if not self.rig:
            return None
        mode=self.rig[2]
        if mode is True:
            return "pen"
        return mode or None

    def _rig_button_text(self):
        target=self._rig_trial()
        if target=="piece_pick":
            return "验收视觉定位取放棋子"
        if target=="piece_cell":
            return "验收视觉定位单格落子"
        if target and target.startswith("piece_cell"):
            return f"验收第 {target[10:]} 格落子"
        if target=="pen":
            return "验收视觉定位取放笔" if self.plane_rig else "验收取放笔"
        if target=="cell":
            return "验收视觉定位单格短横"
        if target and target.startswith("cell"):
            mark = "短横" if (self.fixed_rig or self.plane_rig) else " X"
            return f"验收第 {target[4:]} 格{mark}"
        if target and target.startswith("key"):
            k=int(target[3:])
            return f"验收第 {'i' if k==8 else k} 键"
        if target in ("piano_win","piano_lose","piano_draw"):
            names={"piano_win":"机胜旋律 (1 3 5 8)","piano_lose":"人胜旋律 (5 3 2 1)","piano_draw":"和棋旋律 (1 3 2 1)"}
            return "验收弹琴 · "+names[target]
        if self.plane_rig:
            return "开始棋子视觉对局" if str(self.plane_rig[2]).startswith("piece_") else "开始视觉定位对局"
        return "开始固定工位对局" if self.fixed_rig else "开始对局"

    def refresh(self):
        g = self.game
        can_ask=self.mercy.available and not self.busy and not self.finished and not g.outcome[0]
        if self.has_arm:
            # 真机模式：对局中随时可按（每局一次），由 Round 决定是否生效
            can_ask=not self.finished and not self.arm_mercy.is_set() and not g.outcome[0]
        self.mercy_btn.configure(state="normal" if can_ask else "disabled",
                                 fg=INK if can_ask else MUTE)
        if self.color_mode:
            self.refresh_colors()
        if self.plane_calibrate:
            self.turn.configure(text="5 点视觉平面只读标定")
            self.note.configure(text="绝不上扭矩 · 左侧点击/框选，右侧只读采样")
            return
        if self.has_arm:
            if self.p2_picker is not None:
                self.p2_picker.configure(state="disabled" if self.busy or self.finished else "readonly")
                if self.p2_cell is not None:
                    self.p2_cell.configure(state="disabled" if self.busy or self.finished else "readonly")
                self.players[1].configure(text="JARVIS  ● " + (self.colors.robot or "原标定色"),
                                          fg=COLORS.get(self.colors.robot, INK))
            self.turn.configure(text=self.arm_status,wraplength=365)
            is_piece_plane = bool(self.plane_rig and str(self.plane_rig[2]).startswith("piece_"))
            default_note = ("棋子视觉定位：空爪观察 -> 相机自动找己方棋子 -> 夹起落格 -> 终局演奏。"
                            if is_piece_plane else
                            "视觉平面定位：空爪观察 -> 相机实时找笔与格 -> 取笔画短横并放笔 -> 终局弹琴。"
                            if self.plane_rig else
                            "固定工位：空爪观察 -> 每回合取笔画短横并放笔 -> 终局弹琴。核对支撑与相机。"
                            if self.fixed_rig else "横放粗黑笔，核对外接相机和支撑。")
            self.note.configure(text=self.message or default_note)
            if self.view:
                self.scan.configure(text="确认并继续" if self.request else self._rig_button_text(),
                    state="normal" if self.request or (not self.busy and not self.finished) else "disabled")
            self.halt.configure(text="取消语音   Esc" if self.listening else "停止并释放   Esc",
                                state="normal" if self.busy else "disabled")
            if self.finished:
                self.again.pack()
            self.draw()
            return
        result, _ = g.outcome
        self.mic.configure(state="disabled" if self.busy or result else "normal")
        self.locator.configure(state="disabled" if self.busy else "normal")
        if self.view:
            self.scan.configure(state="disabled" if self.busy or result or (g.moves and not self.paper)
                                else "normal",text="确认落子" if self.paper else "读取棋盘")
            if result:
                self.scan.pack_forget()
            elif not self.scan.winfo_manager():
                self.scan.pack()
        if result:
            turn = {"O":"你赢了", "X":"JARVIS 赢了", "draw":"平局"}[result]
            detail = ("电脑正在播放" if self.busy else "本局曲目") + "《" + self.last.name + "》"
            if self.busy and self.used_mic:
                detail+=" · 正在听音"
            elif self.heard:
                source="麦克风听到" if self.used_mic else "合成音复核"
                notes=" ".join("i" if k==8 else str(k or "—") for k in self.heard)
                status="吻合" if tuple(self.heard)==self.last.keys else "未完全匹配"
                detail+=f"\n{source}  {notes}  ·  {status}"
            if not self.busy:
                self.again.pack(pady=(8,0))
        elif g.pending is not None:
            turn, detail = "轮到 JARVIS", "请在虚线处代画 X，按 Ctrl + 回车确认。"
        elif self.want_ai():
            turn, detail = "JARVIS 正在思考", ""
        elif self.paper:
            turn, detail = "轮到你了", "画一个 O，按 Ctrl + 回车确认。"
        else:
            turn = "你先下" if not g.moves else "轮到你了"
            detail = "点击空格落子" if g.moves or self.piece_demo else "点击空格落子   ·   Ctrl + 回车拍手绘棋盘"
        self.turn.configure(text=turn)
        self.note.configure(text=self.message or detail, fg=MUTE)
        self.board.configure(cursor="hand2" if not (result or self.busy or self.paper) else "arrow")
        self.draw()

    def draw(self):
        c=self.board;c.delete("all")
        w,h=c.winfo_width(),c.winfo_height()
        n=self.config.n
        d=min(w,h)/n
        ox,oy=(w-d*n)/2,(h-d*n)/2
        self.geometry=(ox,oy,d)
        line=() if self._rig_trial() else self.game.outcome[1]
        for i,mark in enumerate(self.game.board):
            x,y=ox+(i%n+.5)*d,oy+(i//n+.5)*d
            r=d*.48
            pending=self.game.pending==i
            bg=GOLD if i in line else SOFT if pending or self.game.moves[-1:]==[i] else "#F2F5FA"
            c.create_rectangle(x-r,y-r,x+r,y+r,fill=bg,outline="")

            p=d*.235
            if mark=="O":
                ink=COLORS.get(self.cell_colors.get(i),self.human_ink) if self.color_mode else RED
                c.create_oval(x-p,y-p,x+p,y+p,outline=ink,width=max(1,round(d*.068)),tags=f"piece_{i}")
            elif mark=="X" or pending:
                if self.piece_demo or (self.plane_rig and str(self.plane_rig[2]).startswith("piece_")):
                    ink=self.robot_ink if self.color_mode else COLORS.get(self.colors.robot, BLUE)
                    if self.colors.extra:
                        ink=COLORS.get(self.cell_colors.get(i),INK)
                    kw={"outline":ink,"width":max(1,round(d*.05))}
                    if pending:
                        kw["dash"]=(5,6)
                    else:
                        kw["fill"]=ink
                    c.create_oval(x-p,y-p,x+p,y+p,tags=f"piece_{i}",**kw)
                elif self.fixed_rig or self.plane_rig:
                    c.create_line(x-p,y,x+p,y,fill=BLUE,width=max(5,int(d*.075)),
                                  capstyle="round",dash=(5,6) if pending else ())
                else:
                    for k in (1,-1):
                        c.create_line(x-p,y-p*k,x+p,y+p*k,fill=BLUE,width=max(4,int(d*.065)),
                                      capstyle="round",dash=(5,6) if pending else ())

        if self.color_mode and line and self.game.board[line[0]]=="X":
            if self.stroke_started is None:
                self.stroke_started=monotonic()
                self.animate_stroke()
            fraction=min(1.,(monotonic()-self.stroke_started)/.55)
            x0,y0=ox+(line[0]%n+.5)*d,oy+(line[0]//n+.5)*d
            dx,dy=(line[-1]%n-line[0]%n)*d,(line[-1]//n-line[0]//n)*d
            coords=(x0,y0,x0+dx*fraction,y0+dy*fraction)
            for color,width in ((WHITE,.115),(self.robot_ink,.062)):
                c.create_line(*coords,fill=color,width=max(2,d*width),capstyle="round",tags="victory")

    def animate_stroke(self):
        started=self.stroke_started
        def advance():
            if self.closing or self.stroke_started!=started:
                return
            self.draw()
            if monotonic()-started<.56:
                self.root.after(20,advance)
        self.root.after(20,advance)

    def ready_colors(self):
        if self.piece_demo and self.color_error:
            # 试玩允许沿用顶栏所示配色。实机仍须先处理失败的选色。
            self.color_error=False
            self.color_text.set("")
            return True
        if self.color_mode and (self.color_error or self.color_text.get().strip()):
            self.message="请先应用设置或重置。"
            self.refresh()
            return False
        return True

    def click(self, event):
        if self.has_arm or self.busy or self.paper or self.game.outcome[0] or self.want_ai():
            return
        if not self.ready_colors():
            return
        x,y,d = self.geometry
        a,b = int((event.x-x)//d), int((event.y-y)//d)
        n=self.config.n
        if 0<=a<n and 0<=b<n and not self.game.board[b*n+a]:
            self.message = ""
            cell=b*n+a
            self.game.human(cell)
            if self.piece_demo and self.colors.human_extra:
                self.cell_colors[cell]=self.next_color
                self.next_color=""
            self.after_move()

    def after_move(self):
        result,_ = self.game.outcome
        if result:
            self.scoreboard[result]+=1
            self.last = score = ending(self.game.board,self.config)
            self.used_mic=self.microphone.get()
            self.start("heard", lambda token: perform(score,token,microphone=self.used_mic,on_start=lambda:None))
        elif self.want_ai():
            self.refresh()
            self.busy = True
            self.root.after(360,self.reply)
        else:
            self.refresh()

    def reply(self):
        self.busy = False
        if self.closing:
            self.root.destroy()
            return
        index,_ = choose_with_mercy(self.game.board,self.mercy,self.config)
        self.mercy_note="（这一手让了你）" if index!=decide_move(self.game.board,self.config)[0] else ""
        self.game.suggest(index)
        if self.paper:
            if self.centers:
                self.x_targets.append(dict(move=len(self.game.moves)+1,
                                           resolution=self.centers["resolution"],
                                           **pixel_plan(self.centers,[index])[0]))
            self.refresh()
        else:
            if self.piece_demo and self.colors.extra:
                team=self.colors.robot_colors
                self.cell_colors[index]=team[self.game.board.count("X") % len(team)]
            self.game.confirm_x()
            self.after_move()

    def take(self,event=None):
        if self.piece_demo:
            return "break"
        if self.has_arm:
            if event is None:
                self.arm_click()
            return "break"
        if self.game.outcome[0]:
            return self.locate_keys()
        if self.busy or (self.game.moves and not self.paper):
            return
        self.message = "正在看棋盘…"
        self.start("board", self.view.board if self.view else read_wrist)
        return "break"

    def locate_keys(self,event=None):
        if self.piece_demo or self.has_arm or self.busy or self.closing:
            return "break"
        self.keyboard=None
        self.message="正在寻找 8 个琴键…"
        self.start("piano",self.view.piano if self.view else find_piano)
        return "break"

    def arm_click(self):
        if self.finished or self.closing:
            return
        if self.request:
            if self.view and (self.view.error or monotonic()-self.view.stamp>1):
                self.stop()
                return
            self.request.set()
            self.request=None
            self.message="正在核对…"
            self.refresh()
        elif not self.busy:
            if not self.view or self.view.error or not self.view.seq or monotonic()-self.view.stamp>1:
                self.message="请先确认腕部相机已正常显示。"
                self.refresh()
                return
            if not self.ready_colors():
                return
            self.sweep_enabled=self.color_mode and self.sweep_var.get()
            self.physical_ending=self.piano_switch.get() if self.piano_switch is not None else None
            self.arm_status="正在检查示教记录"
            self.start("arm",self.play_physical)

    def play_physical(self,token):
        def confirm(message):
            action=Event()
            self.q.put(("approve",(message,action)))
            while not token.is_set():
                if action.wait(.05):
                    return not token.is_set()
            return False
        def notify(message,board,pending):
            self.q.put(("progress",(message,board,pending)))
        # 真机对局：让 Round 能读到「让我一步」标志
        self.arm_mercy.clear()
        if self.view is not None:
            self.view.mercy_flag=self.arm_mercy
        if self.plane_rig:
            from .plane_desk import run_plane_session
            rig_path,port,mode,accept_goal_enable,use_mic=self.plane_rig
            return run_plane_session(
                rig_path,port,self.view,token,confirm,notify,
                mode=mode,authorized=True,
                colors=self.colors,victory_sweep=self.sweep_enabled,
                physical_ending=self.physical_ending,
                config=self.config,
                notify_colors=lambda cells:self.q.put(("piece_colors",cells)),
                accept_goal_write_enable=accept_goal_enable,
                use_mic=use_mic,
            )
        if self.fixed_rig:
            from .fixed_desk import run_fixed_session
            rig_path,port,mode,accept_goal_enable,use_mic=self.fixed_rig
            return run_fixed_session(
                rig_path,port,self.view,token,confirm,notify,
                mode=mode,authorized=True,
                accept_goal_write_enable=accept_goal_enable,
                use_mic=use_mic,
            )
        from .chess_session import run_session
        root,port,_=self.rig
        return run_session(root,port,self.view,token,confirm,notify,authorized=True,trial=self._rig_trial())

    def start(self, kind, task):
        self.busy = True
        self.cancel = token = Event()
        self.refresh()
        def run():
            try:
                self.q.put((kind,task(token)))
            except AmbiguousColors:
                self.q.put(("ignored_colors",None))
            except Exception as error:
                if kind=="colors":
                    self.q.put(("color_error",str(error) if isinstance(error,ValueError) else "语音设置失败，请分开说棋盘、连胜条件和配色，或手动设置。"))
                elif kind=="mercy":
                    # 没麦克风也不影响求饶生效，只是没听到那句话
                    self.q.put(("mercy",""))
                elif isinstance(error,(ValueError,RobotError)):
                    self.q.put(("error",str(error)))
                else:
                    self.q.put(("error","请核对本机示教、验收记录和设备状态。" if kind=="arm" else
                                "找琴失败，请确认外接相机可用。" if kind=="piano" else
                                "未收到棋盘照片。" if kind=="board" else
                                "请检查麦克风和扬声器。" if self.used_mic else "无法播放本局曲目。"))
        Thread(target=run,daemon=kind!="arm").start()

    def stop(self,event=None):
        if self.listening:
            self.cancel.set()
            return
        if self.busy and (self.has_arm or not self.want_ai()):
            self.cancel.set()
            if self.has_arm:
                self.request=None
                self.message="已请求停止，未确认释放时请独立断电。"
                self.refresh()

    def poll(self):
        try:
            kind,data = self.q.get_nowait()
        except Empty:
            if not self.closing:
                self.timer = self.root.after(30,self.poll)
            return
        try:
            if kind=="mercy":
                self._mercy_result(data)
                self.timer=self.root.after(30,self.poll)
                return
            if kind in ("colors","color_error","ignored_colors"):
                self.listening=self.busy=False
                if self.closing:
                    self.root.destroy()
                    return
                if self.cancel.is_set():
                    self.message="已取消语音设置，保留原设置。"
                elif kind=="ignored_colors":
                    self.message=self.before_listening
                elif kind=="color_error":
                    self.color_error=True
                    self.message=data
                else:
                    try:
                        self.apply_setup(data)
                    except (OSError,ValueError) as exc:
                        self.color_error=True
                        self.message=str(exc)
                self.refresh()
                self.timer=self.root.after(30,self.poll)
                return
            if self.has_arm:
                if kind=="piece_colors":
                    self.cell_colors=data
                elif kind in ("progress","approve"):
                    if not self.cancel.is_set():
                        if kind=="approve":
                            self.message,self.request=data
                        else:
                            status,board,pending=data
                            try:
                                # 相机先发快照，后台随后才核对落子。单格验收允许孤立 X。
                                if not self._rig_trial():
                                    judge(tuple(board), self.game.config)
                            except ValueError as exc:
                                self.arm_status="棋盘识别异常"
                                self.message=f"{exc} 保留上次棋盘，请保持运动区清空。"
                            else:
                                self.arm_status,self.game.board,self.game.pending=status,tuple(board),pending
                                self.message="正在执行，请保持运动区清空。"
                else:
                    self.request=None
                    self.busy=False
                    self.finished=True
                    if kind=="arm" and isinstance(data,dict) and data.get("task")=="plane_piece_pick":
                        self.arm_status="取放棋子已回位并释放"
                        verdict="原地放回对齐已核对" if data.get("returned_piece_aligned") else "请现场核对棋子位置"
                        self.message=f"棋子取放验收完成 · {verdict} · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task")=="plane_piece_cell":
                        self.arm_status=f"第 {data['cell']} 格落子已回位并释放"
                        self.game.board=tuple(data["after"])
                        self.game.pending=None
                        verdict="视觉已确认新增棋子" if data.get("piece_verified") else "视觉未确认棋子"
                        self.message=f"第 {data['cell']} 格落子完成 · {verdict} · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task")=="plane_piece_round":
                        self.arm_status={"X":"JARVIS 赢了","O":"你赢了","draw":"平局"}.get(data.get("result"),"对局结束")
                        self.game.board=tuple(data.get("board",self.game.board))
                        self.game.pending=None
                        notes=" ".join("i" if k==8 else str(k) for k in data.get("keys",()))
                        end_txt="实机弹琴" if data.get("ending_mode")=="physical_piano" else "电脑音频演奏"
                        self.message=f"棋子对局与{end_txt}({notes})完成并已回位 · 扭矩释放={data.get('torque_release_confirmed')}"
                        if data.get("swept_cells"):
                            self.message="已悬空划过 "+" → ".join(map(str,data["swept_cells"]))+" 格。"+self.message
                    elif kind=="arm" and isinstance(data,dict) and data.get("task") in ("fixed_pen","plane_pen"):
                        self.arm_status="取放笔已回位并释放"
                        verdict="放回后笔座对齐已核对" if data.get("returned_pen_aligned") else "请现场核对笔座状态"
                        self.message=f"取放笔验收完成 · {verdict} · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task") in ("fixed_cell","plane_cell"):
                        self.arm_status=f"第 {data['cell']} 格短横已回位并释放"
                        self.game.board=tuple(data["after"])
                        self.game.pending=None
                        verdict="视觉已确认新增短横" if data.get("mark_verified") else "视觉未确认短横"
                        self.message=f"第 {data['cell']} 格验收完成并已放笔 · {verdict} · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task") in ("fixed_piano","plane_piano"):
                        self.arm_status="机械臂弹琴完成并已释放"
                        notes=" ".join("i" if k==8 else str(k) for k in data.get("keys",()))
                        recs=data.get("piano_records") or []
                        mic_txt=(" · 麦克风听到 " + " ".join("—" if r.get("heard_key") is None else ("i" if r["heard_key"]==8 else str(r["heard_key"])) for r in recs)
                                 if any(r.get("mic_enabled") for r in recs) else " · 未开麦克风（实机物理按键，非合成音）")
                        self.message=f"实机按键 {notes}{mic_txt} · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task") in ("fixed_round","plane_round"):
                        self.arm_status={"X":"JARVIS 赢了","O":"你赢了","draw":"平局"}.get(data.get("result"),"对局结束")
                        self.game.board=tuple(data.get("board",self.game.board))
                        self.game.pending=None
                        notes=" ".join("i" if k==8 else str(k) for k in data.get("keys",()))
                        self.message=f"对局与实机弹琴({notes})完成并已回位 · 扭矩释放={data.get('torque_release_confirmed')}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task")=="pen_return":
                        self.arm_status="已回位"
                        self.message="请现场核对笔是否被夹起并放回。"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task")=="cell_trial":
                        self.arm_status="单格 X 已回位"
                        self.game.board=tuple(data["after"])
                        self.game.pending=None
                        verdict="视觉已检出 X" if data.get("mark_verified") else "未检出清晰 X，请现场核对"
                        self.message=f"第 {data['cell']} 格验收完成并已放笔 · {verdict}"
                    elif kind=="arm" and isinstance(data,dict) and data.get("task")=="key_trial":
                        self.arm_status="单键已回位"
                        exp="i" if data["expected"]==8 else str(data["expected"])
                        heard=data.get("heard")
                        heard_text="—" if heard is None else ("i" if heard==8 else str(heard))
                        verdict="音高吻合" if data.get("pitch_verified") else "音高未匹配，请现场核对"
                        self.message=f"第 {exp} 键验收完成 · 麦克风听到 {heard_text} · {verdict}"
                    elif kind=="arm" and isinstance(data,dict):
                        self.arm_status={"X":"JARVIS 赢了","O":"你赢了","draw":"平局"}[data["result"]]
                        self.game.board=tuple(data["board"])
                        self.game.pending=None
                        self.message="已放笔并回位 · 麦克风听到 "+" ".join("i" if n==8 else str(n) for n in data["heard"])
                    else:
                        self.arm_status="本局已停止"
                        self.message=str(data)
                    if self.closing:
                        if kind=="error" and ("独立断电" in self.message or "释放未确认" in self.message):
                            from tkinter.messagebox import showerror
                            showerror("检查机械臂",self.message,parent=self.root)
                        self.root.destroy()
                        return
                self.refresh()
                self.timer=self.root.after(30,self.poll)
                return
            if self.closing:
                self.root.destroy()
                return
            self.busy = False
            self.message = ""
            try:
                if self.cancel.is_set():
                    self.message = "已停止。"
                elif kind=="error":
                    self.message = data
                elif kind=="heard":
                    self.report(data)
                elif kind=="piano":
                    self.keyboard=data
                    self.message="找到 8 个白键    1  2  3  4  5  6  7  i"
                    if self.last:
                        pixels=melody_pixels(self.last,data)
                        keys=[data["labels"][p["number"]-1] for p in pixels]
                        self.message+="\n本局旋律    "+" → ".join(keys)
                        self.save_record(dict(visual_notes=keys,piano_targets=pixels,resolution=data["resolution"]))
                    elif self.game.pending is not None:
                        self.message+="\n请在虚线处代画 X，按 Ctrl + 回车确认。"
                    elif self.paper:
                        self.message+="\n画一个 O，按 Ctrl + 回车确认。"
                    else:
                        self.message+="\n点击空格落子，或 Ctrl + 回车拍手绘棋盘"
                elif kind=="board":
                    self.root.lift()
                    if isinstance(data,(GridReading,FrameReading)):
                        self.message = data.message
                    else:
                        cells=data.board if isinstance(data,PaperReading) else data
                        if self.game.moves or any(cells):
                            if self.game.pending is not None and cells.count("O")==self.game.board.count("O")+1:
                                self.game.observe_reply(cells)
                            else:
                                self.game.observe(cells)
                        self.centers=data.centers if isinstance(data,PaperReading) else None
                        self.paper = True
                        self.after_move()
            except ValueError as error:
                self.message = str(error)
            except OSError:
                self.message = "本局记录未保存。"
            self.refresh()
        except Exception as exc:
            self.busy = False
            self.message = f"界面状态异常（{type(exc).__name__}），请核对现场与释放状态。"
            self.refresh()
        if not self.closing:
            self.timer = self.root.after(30,self.poll)

    def report(self,heard):
        self.heard = heard
        self.save_record(dict(audio_source="麦克风" if self.used_mic else "合成波形",
                              expected=self.last.keys,heard=heard,matched=tuple(heard)==tuple(self.last.keys)))

    def save_record(self,details):
        result = self.game.outcome[0]
        log=PROJECT/"runtime"/"chess-music"
        log.mkdir(exist_ok=True,parents=True)
        with (log/datetime.now().strftime("%Y%m%d-%H%M%S-%f.json")).open("x",encoding="utf8") as f:
            json.dump(dict(n=self.config.n,k=self.config.k,cell_colors={str(i+1):c for i,c in self.cell_colors.items()},
                           moves=[i+1 for i in self.game.moves],board=self.game.board,result=result,
                           opponent="JARVIS",paper=self.paper,x_targets=self.x_targets,
                           arm_motion=False,**details),f,ensure_ascii=False,indent=2)

    def close(self):
        if self.view and not self.closing:
            self.root.after_cancel(self.view_timer)
            self.view.close()
        if self.busy:
            self.closing=True
            self.cancel.set()
            if self.observe_stop:
                self.observe_stop()
        else:
            if self.observe_cleanup:
                self.observe_cleanup()
            self.root.after_cancel(self.timer)
            self.root.destroy()


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--piece-demo",action="store_true",help="彩色棋子屏幕试玩，不打开串口或相机")
    parser.add_argument("--rig",type=Path)
    parser.add_argument("--fixed-rig",type=Path,help="新固定工位示教 JSON（空爪观察/取放笔/画短横/对局/弹琴）")
    parser.add_argument("--fixed-mode",default="round",help="固定工位模式：pen/cell1-9/key1-8/piano_win/piano_lose/piano_draw/round")
    parser.add_argument("--plane-rig",type=Path,help="观察位 5 点视觉平面标定 JSON")
    parser.add_argument("--plane-mode",default="round",help="视觉平面模式：pen/cell/cell1-9/key1-8/piano_win/piano_lose/piano_draw/round/piece_pick/piece_cell/piece_cell1-9/piece_round")
    parser.add_argument("--plane-calibrate",action="store_true",help="启动单窗口 5 点只读视觉标定向导（绝不上扭矩）")
    parser.add_argument("--mic",action="store_true",help="弹琴时启用麦克风听音核验")
    parser.add_argument("--port")
    parser.add_argument("--confirm",action="store_true")
    parser.add_argument("--observe",action="store_true",help="在相机窗口中显示观察位控制")
    parser.add_argument("--accept-goal-write-enable",action="store_true")
    trial_group=parser.add_mutually_exclusive_group()
    trial_group.add_argument("--pen-test",action="store_true")
    trial_group.add_argument("--cell-test",type=int,choices=range(1,10),metavar="1-9")
    trial_group.add_argument("--key-test",type=int,choices=range(1,9),metavar="1-8")
    args=parser.parse_args(argv)
    if args.piece_demo and any((args.rig,args.fixed_rig,args.plane_rig,args.plane_calibrate,args.observe,
                                args.confirm,args.port,args.accept_goal_write_enable,args.mic)):
        parser.error("屏幕试玩不能与设备参数混用")
    trial=("pen" if args.pen_test else
           f"cell{args.cell_test}" if args.cell_test is not None else
           f"key{args.key_test}" if args.key_test is not None else None)
    rig=None
    fixed_rig=None
    plane_rig=None
    plane_calibrate=None
    if args.accept_goal_write_enable and not (args.observe or args.fixed_rig or (args.plane_rig and not args.plane_calibrate)):
        parser.error("仅 --observe、--fixed-rig 或 --plane-rig 支持写目标使能兼容选项")
    if args.fixed_rig is None and args.fixed_mode != "round":
        parser.error("--fixed-mode 仅适用于 --fixed-rig 模式")
    if (args.plane_rig is None or args.plane_calibrate) and args.plane_mode != "round":
        parser.error("--plane-mode 仅适用于 --plane-rig 执行模式")
    if args.mic and not (args.fixed_rig or (args.plane_rig and not args.plane_calibrate)):
        parser.error("--mic 仅适用于 --fixed-rig 或 --plane-rig 执行模式")
    if args.plane_calibrate:
        if (args.confirm or args.dry_run or args.rig or args.fixed_rig or args.observe
                or trial is not None or not args.port):
            parser.error("5 点只读标定需要 --plane-calibrate --port COMx，且严禁与 --confirm/--dry-run/--rig/--fixed-rig/--observe 混用")
        from .plane_map import DEFAULT_PLANE_RIG_PATH
        plane_calibrate=((args.plane_rig or DEFAULT_PLANE_RIG_PATH),args.port.upper())
    elif args.observe:
        if not args.confirm or (args.port or "").upper()!="COM3" or args.dry_run or args.rig or args.fixed_rig or args.plane_rig or trial:
            parser.error("观察位需要 --observe --port COM3 --confirm，不能同时运行其他动作")
    elif args.plane_rig is not None:
        from .plane_map import normalize_plane_mode
        try:
            mode=normalize_plane_mode(args.plane_mode)
        except ValueError as err:
            parser.error(str(err))
        if not (args.confirm and args.port and not args.dry_run and not args.rig and not args.fixed_rig and trial is None):
            parser.error("视觉平面真机模式需要同时指定 --plane-rig、--port、--confirm，且不与 --rig/--fixed-rig/--dry-run 混用")
        plane_rig=(args.plane_rig,args.port.upper(),mode,args.accept_goal_write_enable,args.mic)
    elif args.fixed_rig is not None:
        from .fixed_rig import normalize_mode
        try:
            mode=normalize_mode(args.fixed_mode)
        except ValueError as err:
            parser.error(str(err))
        if not (args.confirm and args.port and not args.dry_run and not args.rig and trial is None):
            parser.error("固定工位真机模式需要同时指定 --fixed-rig、--port、--confirm，且不与旧 --rig/--dry-run 混用")
        fixed_rig=(args.fixed_rig,args.port.upper(),mode,args.accept_goal_write_enable,args.mic)
    elif args.confirm or args.rig or args.port or trial is not None:
        if not (args.confirm and args.rig and args.port and not args.dry_run):
            parser.error("真机需要同时指定 --rig、--port、--confirm，不能和 --dry-run 混用。")
        rig=(args.rig,args.port.upper(),trial)
    root=tk.Tk()
    if args.dry_run:root.withdraw()
    view=None
    if not args.dry_run and not args.piece_demo:
        from .wrist_view import WristView
        view=WristView().start()
    desk=ChessDesk(root,view,rig,fixed_rig=fixed_rig,plane_rig=plane_rig,plane_calibrate=plane_calibrate,piece_demo=args.piece_demo)
    if args.observe:
        from .return_view import panel
        controls=tk.Frame(desk.board.master,bg=WHITE)
        controls.pack(side="bottom",fill="x",before=desk.board)
        panel(args.accept_goal_write_enable,near_start=True,allow_supported=True,allow_any_safe=True,smooth=True,host=controls,desk=desk)
    if args.dry_run:
        root.update_idletasks()
        desk.close()
    else:
        root.deiconify()
        root.lift()
        root.attributes("-topmost", True)
        root.after(500, lambda: root.attributes("-topmost", False))
        root.mainloop()


if __name__=="__main__":
    main()
