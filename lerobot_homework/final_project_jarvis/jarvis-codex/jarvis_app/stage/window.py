"""Interactive rehearsal, deliberately separate from on-site equipment supervision."""

import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, simpledialog, ttk

from ..agent import ProviderError
from ..arm_widgets import (
    AMBER,
    FONT,
    GREEN,
    INK,
    LINE,
    MUTED,
    PAPER,
    RED,
    WHITE,
    button,
    center,
    label,
    panel,
)
from ..balls import read_png
from ..camera import snapshot
from ..hearing import AudioUnavailable, Hearing
from ..robot import Cancelled, check_cancel
from . import sheet
from .director import Director
from .display import Stage
from .language import MAX_TEXT
from .model import COLORS, SHAPES, Board
from .recipe import checklist
from .rehearsal import FAULTS
from .sound import Audition, export
from .vision import review

EXAMPLES = (
    "如果有红球就先把它放进左盒，再弹小星星，否则即兴创作一段轻柔的曲子",
    "用135开头，创作一段欢快的旋律，16个音",
    "只用135，编一段8个音的欢快旋律",
    "先把最容易夹的物品放进右盒，再按剩下的颜色从左到右弹",
    "根据桌面上的颜色编一首曲子",
    "先把绿色方块放进右盒，再用桌上球的颜色作曲",
    "把红球放进左盒，接着把绿方块放进右盒，最后弹一段原创旋律",
    "如果红球比蓝球多，就把所有红球放进左盒，否则弹欢乐颂",
    "保留开头，换个结尾",
    "改成温柔一点",
    "桌上还有什么",
    "记住节目星光，如果有红球就把它放进左盒再弹小星星，否则根据桌面上的颜色编一首曲子",
    "表演星光",
    "有哪些节目",
)
PIECES = ("空",) + tuple(c + s for s in SHAPES for c in COLORS)


class Studio:
    def __init__(self, root, provider=None, hearing=None, *, seed=None):
        self.root = root
        self.d = Director(provider=provider, seed=seed)
        self.hearing = hearing or Hearing()
        self.cancel = self.timer = self.shown = None
        self.example = EXAMPLES[0]
        self.events = Queue()
        self.closing = self.busy = self.stopping = False
        self.command = tk.StringVar(master=root)
        self.status = tk.StringVar(master=root, value="桌面已就绪")
        self.sound = tk.BooleanVar(master=root, value=True)
        self.layout()
        self.command.trace_add("write", self.typing)
        self.say("JARVIS", "试试「" + EXAMPLES[0] + "」。也可以调整桌面，再发同一句话看选择如何变化。")
        self.controls()
        self.entry.focus_set()
        root.bind("<Escape>", lambda _: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(25, self.poll)

    def layout(self):
        root = self.root
        root.title("JARVIS  /  桌面与钢琴  ·  仅模拟")
        root.configure(bg=PAPER)
        root.grid_columnconfigure(0, weight=5, uniform="columns")
        root.grid_columnconfigure(1, weight=6, uniform="columns")
        root.grid_rowconfigure(1, weight=1)
        header = tk.Frame(root, bg=INK, padx=18, pady=10)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        label(header, "JARVIS", size=17, bold=True, bg=INK, color=WHITE).pack(side="left")
        label(header, "桌面与钢琴   /   模拟演示", size=11, bold=True, bg=INK, color="#80e4ca").pack(
            side="left", padx=18
        )
        self.stop_btn = button(header, "停止  Esc", self.stop, fill=RED, pad=16)
        self.stop_btn.pack(side="right")
        mode = "本地 + DeepSeek" if self.d.provider.name == "deepseek" else "本地演示  ·  无需密钥"
        label(header, mode, bg=INK, color="#d8e7ed", size=9).pack(side="right", padx=18)

        chat = panel(root)
        chat.grid(row=1, column=0, sticky="nsew", padx=(14, 6), pady=(14, 5))
        chat.grid_columnconfigure(0, weight=1)
        chat.grid_rowconfigure(1, weight=1)
        cap = tk.Frame(chat, bg=WHITE)
        cap.grid(row=0, column=0, sticky="ew", padx=15, pady=(12, 6))
        label(cap, "告诉我你的想法", size=13, bold=True).pack(side="left")
        self.help_btn = button(
            cap, "指令示例", lambda: self.fill(self.example), fill=LINE, color=INK, pad=8
        )
        self.help_btn.pack(side="right")
        messages = tk.Frame(chat, bg=WHITE)
        messages.grid(row=1, column=0, sticky="nsew", padx=(9, 4))
        scroll = ttk.Scrollbar(messages)
        self.history = tk.Text(
            messages,
            wrap="word",
            width=18,
            height=3,
            font=(FONT, 10),
            bg=WHITE,
            fg=INK,
            bd=0,
            padx=6,
            pady=3,
            highlightthickness=0,
            state="disabled",
            spacing2=4,
            yscrollcommand=scroll.set,
        )
        scroll.configure(command=self.history.yview)
        scroll.pack(side="right", fill="y")
        self.history.pack(fill="both", expand=True)
        for name, color in (("你", MUTED), ("JARVIS", GREEN), ("模拟", AMBER), ("提示", RED)):
            self.history.tag_configure(
                name, foreground=color, font=(FONT, 9, "bold"), spacing1=6, spacing3=3
            )
        self.history.tag_configure("content", spacing3=6)
        examples = tk.Frame(chat, bg=WHITE)
        examples.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 7))
        self.samples = ttk.Combobox(examples, state="readonly", values=EXAMPLES, width=15, font=(FONT, 9))
        self.samples.set("选择一句示例，填入后可修改")
        self.samples.pack(fill="x", ipady=4)
        self.samples.bind("<<ComboboxSelected>>", lambda _: self.fill(self.samples.get()))
        self.entry = ttk.Entry(chat, textvariable=self.command, font=(FONT, 11))
        self.entry.grid(row=3, column=0, sticky="ew", padx=14, ipady=7)
        self.entry.bind("<Return>", lambda _: self.send())
        actions = tk.Frame(chat, bg=WHITE)
        actions.grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 14))
        self.send_btn = button(actions, "生成方案", self.send)
        self.send_btn.pack(side="right")
        self.voice_btn = button(actions, "语音填入", self.voice, fill=LINE, color=INK, pad=8)
        self.voice_btn.pack(side="left")
        self.edit_btn = button(actions, "改桌面", self.edit_board, fill=LINE, color=INK, pad=8)
        self.edit_btn.pack(side="left", padx=(6, 0))
        self.sheet_btn = button(actions, "任务单", self.save_sheet, fill=LINE, color=INK, pad=8)
        self.sheet_btn.pack(side="left", padx=(6, 0))

        scene = panel(root)
        scene.grid(row=1, column=1, sticky="nsew", padx=(6, 14), pady=(14, 5))
        scene.grid_columnconfigure(0, weight=1)
        scene.grid_rowconfigure(1, weight=1)
        cap = tk.Frame(scene, bg=WHITE)
        cap.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 7))
        self.scene_title = label(cap, "模拟桌面", size=12, bold=True)
        self.scene_title.pack(side="left")
        self.board_btns = []
        for text, fn in (("重置", self.reset), ("拍一张", self.photo), ("读图片", self.image)):
            b = button(cap, text, fn, fill=LINE, color=INK, pad=7)
            b.pack(side="right", padx=(5, 0))
            self.board_btns.append(b)
        self.stage = Stage(scene, self.d.board)
        self.stage.grid(row=1, column=0, sticky="nsew", padx=12)
        self.now = label(scene, "夹爪为位置示意，亮起的琴键对应当前音符。", size=9, color=MUTED)
        self.now.grid(row=2, column=0, sticky="ew", padx=14, pady=(2, 7))
        task = tk.Frame(scene, bg=PAPER, padx=12, pady=9)
        task.grid(row=3, column=0, sticky="ew", padx=13, pady=(0, 10))
        task.grid_columnconfigure(0, weight=1)
        self.plan_title = label(task, "等待指令", bold=True, bg=PAPER, size=10)
        self.plan_title.grid(row=0, column=0, sticky="ew")
        self.summary = tk.Label(
            task,
            text="生成方案后，在这里核对放置位置和乐曲。",
            bg=PAPER,
            fg=MUTED,
            font=(FONT, 9),
            height=3,
            anchor="nw",
            justify="left",
            wraplength=460,
        )
        self.summary.grid(row=1, column=0, sticky="ew")
        task.bind(
            "<Configure>", lambda event: self.summary.configure(wraplength=max(120, event.width - 30))
        )
        bottom = tk.Frame(scene, bg=WHITE)
        bottom.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 12))
        self.run_btn = button(bottom, "开始模拟", self.run, pad=15)
        self.run_btn.pack(side="right")
        self.save_btn = button(bottom, "保存 WAV", self.save, fill=LINE, color=INK, pad=7)
        self.save_btn.pack(side="left")
        self.audio_toggle = tk.Checkbutton(
            bottom,
            text="试听",
            variable=self.sound,
            fg=INK,
            bg=WHITE,
            activebackground=WHITE,
            font=(FONT, 9),
        )
        self.audio_toggle.pack(side="left", padx=5)
        self.fault = ttk.Combobox(bottom, values=list(FAULTS.values()), width=11, state="readonly")
        self.fault.current(0)
        self.fault.pack(side="left", ipady=4)
        bottom_bar = tk.Frame(root, bg=PAPER, padx=16, pady=7)
        bottom_bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        label(bottom_bar, "", bg=PAPER, color=MUTED, size=9, textvariable=self.status).pack(side="left")
        label(bottom_bar, "仅模拟  ·  不连接机械臂  ·  图片本地处理", bg=PAPER, color=MUTED, size=9).pack(
            side="right"
        )
        root.update_idletasks()
        root.minsize(min(950, root.winfo_screenwidth() - 24), min(610, root.winfo_screenheight() - 72))
        center(root, max(1100, root.winfo_reqwidth()), max(720, root.winfo_reqheight()))

    def say(self, who, message):
        log = self.history
        log.configure(state="normal")
        log.insert("end", who + "\n", who)
        log.insert("end", message + "\n", "content")
        if int(log.index("end-1c").split(".")[0]) > 600:
            log.delete("1.0", "101.0")
        log.see("end")
        log.configure(state="disabled")

    def controls(self):
        idle = not (self.busy or self.closing)

        def allow(widget, valid=True, mode="normal"):
            widget.configure(state=mode if idle and valid else "disabled")

        allow(self.entry)
        allow(self.send_btn, bool(self.command.get().strip()))
        allow(self.voice_btn, self.hearing.recorder and self.hearing.asr)
        allow(self.edit_btn)
        allow(self.help_btn)
        allow(self.audio_toggle)
        allow(self.samples, mode="readonly")
        allow(self.fault, mode="readonly")
        for b in self.board_btns:
            allow(b)
        allow(
            self.run_btn, self.shown is not None and self.shown is self.d.pending and not self.command.get()
        )
        allow(self.save_btn, self.shown and self.shown.score)
        allow(self.sheet_btn, self.shown and self.shown is self.d.pending and not self.shown.preview)
        self.stop_btn.configure(state="disabled" if self.closing else "normal")

    def clear(self, text="新指令需要重新核对。"):
        self.shown = None
        self.example = EXAMPLES[0]
        self.help_btn.configure(text="指令示例")
        self.plan_title.configure(text="等待指令", fg=INK)
        self.summary.configure(text=text)
        self.stage.show(self.d.board)
        self.now.configure(text="夹爪为位置示意，亮起的琴键对应当前音符。")

    def typing(self, *_):
        if self.command.get() and self.shown:
            self.clear()
        self.controls()

    def fill(self, text):
        self.command.set(text)
        self.entry.focus_set()
        self.entry.icursor("end")

    def apply_board(self, board, title):
        self.d.observe(board)
        self.command.set("")
        self.clear("桌面已更新，旧方案已失效。")
        self.scene_title.configure(text=title)
        self.say("JARVIS", board.describe())
        self.status.set("已更新模拟桌面")
        self.controls()

    def reset(self):
        if not self.busy:
            self.apply_board(Board.from_labels("红球", "绿方块", "蓝球"), "模拟桌面")
            self.fault.current(0)

    def edit_board(self):
        if self.busy:
            return
        self.d.discard()
        self.clear()
        self.controls()
        dlg = tk.Toplevel(self.root, bg=WHITE)
        dlg.title("手动摆放模拟物品")
        dlg.transient(self.root)
        body = tk.Frame(dlg, bg=WHITE, padx=18, pady=16)
        body.pack(fill="both", expand=True)
        label(body, "每个取物位最多一件，重新摆放会清空两个盒子。", color=MUTED).pack(anchor="w")
        choices = []
        for i, piece in enumerate(self.d.board.pads, 1):
            row = tk.Frame(body, bg=WHITE)
            row.pack(fill="x", pady=8)
            label(row, f"{i} 号位", bold=True).pack(side="left")
            c = ttk.Combobox(row, state="readonly", values=PIECES, width=18)
            c.set(piece.label if piece else "空")
            c.pack(side="right", ipady=4)
            choices.append(c)

        def finish():
            self.apply_board(Board.from_labels(*(c.get() for c in choices)), "手动摆放")
            dlg.destroy()

        button(body, "取消", dlg.destroy, fill=LINE, color=INK).pack(side="left")
        button(body, "更新模拟桌面", finish).pack(side="right")
        dlg.bind("<Escape>", lambda _: dlg.destroy())
        dlg.update_idletasks()
        center(dlg, dlg.winfo_reqwidth() + 2, dlg.winfo_reqheight() + 2)
        dlg.grab_set()
        self.root.wait_window(dlg)

    def _start(self, label_text, job):
        if self.busy or self.closing:
            return
        self.busy = True
        self.stopping = False
        self.cancel = token = Event()
        self.status.set(label_text)
        self.controls()

        def worker():
            try:
                check_cancel(token)
                kind, data = job(token)
                self.events.put((kind, data))
            except Cancelled:
                self.events.put(("error", "本次任务已取消。"))
            except (AudioUnavailable, ProviderError, ValueError) as error:
                self.events.put(("error", str(error)))
            except Exception:
                self.events.put(("error", "本次处理失败，已停止。请重新核对输入和桌面。"))
            finally:
                self.events.put(("done", None))

        Thread(target=worker, daemon=False).start()

    def send(self):
        if self.busy or self.closing:
            return
        raw = self.command.get().strip()
        if not 1 <= len(raw) <= MAX_TEXT:
            self.d.discard()
            self.clear()
            self.status.set(f"请输入 1–{MAX_TEXT} 个字符")
            self.controls()
            return
        self.command.set("")
        self.say("你", raw)
        self.clear("正在分析条件和桌面。")
        self._start("正在规划", lambda token: ("plan", self.d.ask(raw, token)))

    def voice(self):
        if not self.busy:
            self.clear("语音仅填入文字，请核对后发送。")
            self._start("正在录音", lambda token: ("voice", self.hearing.recognize(None, token)))

    def _clear_observation(self):
        self.d.discard()
        self.d.uncertain = True
        self.clear("待核对新画面。可用重置恢复模拟桌面。")
        self.scene_title.configure(text="旧画面 · 待核对")
        self.controls()

    def image(self):
        if self.busy:
            return
        self._clear_observation()
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PNG", "*.png")])
        if path:
            try:
                self._review(read_png(Path(path)))
            except (OSError, ValueError):
                self.say("提示", "无法读取图片，请选择有效 PNG。")

    def photo(self):
        if self.busy:
            return
        self._clear_observation()
        index = simpledialog.askinteger(
            "拍摄三个取物位",
            "相机编号（0–99）。画面横向分成三等格，每格最多一件。只读取一帧，不保存、不上传照片。",
            minvalue=0,
            maxvalue=99,
            parent=self.root,
        )
        if index is not None:
            self._start("正在拍摄一张照片", lambda token: ("photo", snapshot(index, token)))

    def _review(self, raw):
        try:
            board = review(self.root, raw)
        except (ValueError, tk.TclError):
            self.say(
                "提示", "无法可靠分格，请裁剪到一排三个取物位。每格中央放一件红绿蓝球或正方块，可留空。"
            )
            return
        if board is not None and not self.stopping and not self.closing:
            self.apply_board(board, "照片 · 模拟桌面")

    def save_sheet(self):
        if self.busy or not self.shown or self.shown is not self.d.pending:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            initialfile="JARVIS-任务单.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
            confirmoverwrite=False,
        )
        if path:
            try:
                sheet.save(Path(path), self.shown)
                self.say(
                    "JARVIS",
                    "已导出物品、放置顺序和乐谱。任务单没有授权或舵机目标。\n" + checklist(self.shown),
                )
            except (ValueError, OSError):
                self.say("提示", "请用空盒开始新方案，并选择新的可写文件名。")

    def save(self):
        if self.busy or not self.shown or not self.shown.score:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            initialfile="JARVIS-旋律.wav",
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
            confirmoverwrite=False,
        )
        if path:
            try:
                export(Path(path), self.shown.score)
                self.say("JARVIS", "已保存这段合成试听。")
            except OSError:
                self.say("提示", "请选择新的可写文件名。已有文件不会覆盖。")

    def run(self):
        plan = self.shown
        if (
            self.busy
            or self.closing
            or not plan
            or self.d.pending is not plan
            or self.command.get()
            or plan.preview
        ):
            return
        fault = tuple(FAULTS)[self.fault.current()]
        sound = self.sound.get()
        self.plan_title.configure(text="正在模拟", fg=GREEN)

        def perform(token):
            clip = Audition()
            audio = bool(sound and plan.score)

            def warn():
                self.events.put(("warning", "试听不可用，继续显示模拟琴键。可用保存 WAV 查看乐曲。"))

            def notify(tick):
                if tick.note_index == 0 and audio and not token.is_set():
                    try:
                        clip.begin()
                    except (OSError, RuntimeError):
                        warn()
                self.events.put(("tick", tick))

            try:
                if audio:
                    score = plan.score
                    if fault == "uncertain":
                        from dataclasses import replace

                        score = replace(score, keys=score.keys[:1], beats=score.beats[:1])
                    try:
                        clip.prepare(score, token)
                    except (ImportError, OSError, RuntimeError):
                        audio = False
                        warn()
                return "result", self.d.run(plan, token, notify, fault=fault, realtime=True)
            finally:
                try:
                    clip.close()
                except (RuntimeError, OSError):
                    self.events.put(("warning", "请核对试听是否已停止。"))

        self._start("正在模拟，按 Esc 中止", perform)

    def stop(self):
        if self.busy:
            self.stopping = True
            self.cancel.set()
            self.status.set("正在停止")
        else:
            self.d.discard()
            self.clear("已清空方案。")
            self.status.set("已取消待确认任务")
            self.controls()

    def _show_plan(self, answer):
        self.say("JARVIS", answer.message)
        self.shown = plan = answer.plan
        if not plan:
            self.clear(answer.message)
            if answer.suggestion:
                self.example = answer.suggestion
                self.help_btn.configure(text="填入建议")
            self.status.set("等待补充" if self.d.question else "等待指令")
            return
        self.stage.show(self.d.board, plan.score)
        name = "仅预览" if plan.preview else "待核对"
        self.plan_title.configure(text=f"{name}   ·   {plan.source}   ·   {len(plan.steps)} 步", fg=GREEN)
        self.summary.configure(text="   →   ".join(s.describe() for s in plan.steps))
        self.status.set("此方案仅可查看" if plan.preview else "请核对方案，再开始模拟")

    def _receive(self, kind, data):
        if kind == "done":
            self.busy = False
            self.cancel = None
            if self.stopping:
                self.d.discard()
                self.clear("任务已停止，请核对桌面。")
                self.status.set("已停止")
                self.stopping = False
            if self.closing:
                self.root.destroy()
                return
            self.controls()
            return
        if self.stopping and kind not in ("result", "warning"):
            return
        if kind == "error":
            self.say("提示", data)
            self.clear("请核对输入，重新规划。")
            self.status.set("任务已停止")
        elif kind == "warning":
            self.say("提示", data)
        elif kind == "plan":
            self._show_plan(data)
        elif kind == "photo":
            self._review(data)
            self.status.set("请确认桌面" if self.d.uncertain else "模拟桌面已更新")
        elif kind == "voice":
            self.fill(data)
            self.status.set("请核对识别文字，再点生成方案")
        elif kind == "tick":
            self.stage.show(data.board, self.shown.score, data)
            step = f"第 {data.index} 步   /   "
            if data.key:
                detail = f"{data.action.name}   ·   第 {data.note_index + 1}/{len(data.action.keys)} 音   ·   {data.key} 号键"
            else:
                detail = f"{data.phase}   ·   {data.action.piece.label}   →   {data.action.bin}盒"
            self.now.configure(text=step + detail)
        elif kind == "result":
            self.stage.show(data.board, self.shown.score)
            done = data.status == "done"
            self.plan_title.configure(
                text="已完成模拟" if done else "未完成模拟", fg=GREEN if done else RED
            )
            self.now.configure(text=f"已完成 {data.completed} 步   ·   模拟按键 {len(data.keys)} 次")
            self.say("模拟", data.reason + f" 完成 {data.completed} 步，模拟按键 {len(data.keys)} 次。")
            self.status.set("已完成模拟" if done else "任务已停止，请核对结果")
            if data.uncertain_board:
                self.scene_title.configure(text="位置待核对")

    def poll(self):
        self.timer = None
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            self._receive(*event)
            if self.closing and not self.busy:
                return
        self.timer = self.root.after(25, self.poll)

    def close(self):
        self.closing = True
        if self.busy:
            self.stop()
            return
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.root.destroy()
