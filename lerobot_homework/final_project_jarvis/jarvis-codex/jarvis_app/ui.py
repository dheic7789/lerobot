"""Windows 桌面入口。Tk 线程只处理界面，业务运行在一个可取消的工作线程。"""

import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, ttk

from . import __version__
from .agent import MAX_INPUT, Agent, ProviderError
from .balls import detect, read_png
from .diagnostics_ui import Diagnostics
from .hearing import AudioUnavailable
from .motion_plan import POSE_LABELS, load_profile, sample_profile, simulate
from .arm_session import Dialogue
from .piano_demo import KEYS, PIANO, run as run_piano, wav_notes
from .preflight import capture
from .robot import POSES_MM, SOFTWARE_STOP_HINT, Cancelled, RobotError, check_cancel
from .tools import Registry


BUSY_STATUSES = {
    "正在录音", "正在识别语音", "正在处理", "正在读取或执行", "正在查找麦克风",
    "正在生成预览", "正在预演", "正在体检",
    "正在识别琴声", "正在调度琴键",
}
PIANO_FEEDBACK_LABELS = {"sounded": "发声", "miss": "漏音", "uncertain": "听音不确定"}


class Desk:
    def __init__(self, root, provider, controllers, audit, hearing):
        self.root = root
        self.provider = provider
        self.controllers = controllers
        self.audit = audit
        self.hearing = hearing
        self.events = Queue()
        self.cancel = None
        self.history = []
        self.devices = {}
        self.last_event = None
        self.last_state = None
        self.active = False
        self.mode = tk.StringVar(value="mock")
        self.voice_response = tk.BooleanVar(value=False)
        self.preview_enabled = tk.BooleanVar(value=False)
        self.preview_profile = sample_profile()
        self.dialogue = Dialogue(provider, profile=self.preview_profile)
        self.preview_position = self.preview_profile.poses[self.preview_profile.origin]
        self.pending_preview = None
        self.piano_enabled = tk.BooleanVar(value=False)
        self.piano_notes = tk.StringVar(value="1 1 5 5")
        self.piano_feedback_key = tk.StringVar(value="无")
        self.piano_feedback = tk.StringVar(value="漏音")
        self.piano_wav = None
        self.piano_source = tk.StringVar(value="输入 1–7 的键号，用空格分隔。")
        self.diagnostics = None
        self.state = tk.StringVar(value="等待读取")
        self.status = tk.StringVar(value="就绪")
        self.command_text = tk.StringVar()
        self.model_status = tk.StringVar() if hasattr(provider, "load_status") else None
        self._update_title()
        self.root.minsize(810, 540)
        self.root.geometry("990x665")
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(root, padding=(20, 14))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(header, text="Desk JARVIS", font=("Segoe UI", 22, "bold")).pack(side="left")
        ttk.Label(header, text=f"模型  {provider.name.upper()}").pack(side="left", padx=20)
        ttk.Label(header, textvariable=self.status).pack(side="right")

        chat = ttk.Frame(root, padding=(20, 6, 10, 16))
        chat.grid(row=1, column=0, sticky="nsew")
        chat.columnconfigure(0, weight=1)
        chat.rowconfigure(1, weight=1)
        ttk.Label(chat, text="对话").grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.transcript = self._text(chat, row=1, height=15)
        input_row = ttk.Frame(chat)
        input_row.grid(row=2, column=0, sticky="ew", pady=(10, 5))
        input_row.columnconfigure(0, weight=1)
        self.entry = ttk.Entry(input_row, textvariable=self.command_text)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", lambda _: self.send())
        self.send_button = ttk.Button(input_row, text="发送", command=self.send)
        self.send_button.grid(row=0, column=1, padx=(6, 0))
        audio_row = ttk.Frame(chat)
        audio_row.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        audio_row.columnconfigure(0, weight=1)
        self.mic = ttk.Combobox(audio_row, state="disabled", values=(), width=20)
        self.mic.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.scan_button = ttk.Button(audio_row, text="查找麦克风", command=self.scan)
        self.scan_button.grid(row=0, column=1, padx=(0, 6))
        self.record_button = ttk.Button(audio_row, text="录音并发送", command=self.record)
        self.record_button.grid(row=0, column=2)
        self.mic.bind("<<ComboboxSelected>>", lambda _: self._controls())
        self.speech_switch = ttk.Checkbutton(chat, text="语音回复", variable=self.voice_response)
        self.speech_switch.grid(row=4, column=0, sticky="w", pady=(8, 0))
        if self.model_status is not None:
            ttk.Label(chat, textvariable=self.model_status, wraplength=420).grid(row=5, column=0, sticky="w", pady=(5, 0))
        preview_row = ttk.Frame(chat)
        preview_row.grid(row=6, column=0, sticky="w", pady=(8, 0))
        self.preview_switch = ttk.Checkbutton(
            preview_row, text="工位预演", variable=self.preview_enabled, command=self._toggle_preview,
        )
        self.preview_switch.pack(side="left")
        self.profile_button = ttk.Button(preview_row, text="导入工位", command=self.import_profile)
        self.profile_button.pack(side="left", padx=6)
        self.confirm_button = ttk.Button(preview_row, text="确认模拟", command=self.confirm_preview)
        self.confirm_button.pack(side="left")
        self.preview_image = ttk.Button(preview_row, text="球色", width=5, command=self._preview_image)
        self.preview_image.pack(side="left", padx=(6,0))
        self.piano_switch = ttk.Checkbutton(
            preview_row, text="琴键预演", variable=self.piano_enabled, command=self._toggle_piano,
        )
        self.piano_switch.pack(side="left", padx=(12, 0))
        self.piano_panel = ttk.LabelFrame(chat, text="琴键预演 · 模拟按键和发声", padding=(7, 5))
        self.piano_panel.grid(row=7, column=0, sticky="ew", pady=(8, 0))
        self.piano_panel.columnconfigure(1, weight=1)
        ttk.Label(self.piano_panel, text="输入音序").grid(row=0, column=0, padx=(0, 6))
        self.piano_entry = ttk.Entry(self.piano_panel, textvariable=self.piano_notes, width=12)
        self.piano_entry.grid(row=0, column=1, sticky="ew")
        self.piano_wav_button = ttk.Button(self.piano_panel, text="选择 WAV", command=self._choose_piano_wav)
        self.piano_wav_button.grid(row=0, column=2, padx=(6, 0))
        self.piano_notes_button = ttk.Button(self.piano_panel, text="使用音序", command=self._use_piano_notes)
        self.piano_notes_button.grid(row=0, column=3, padx=(6, 0))
        self.balls = ()
        self.ball_button = ttk.Button(self.piano_panel, text="彩球 PNG", command=self._choose_balls)
        self.ball_button.grid(row=0, column=4, padx=4)
        if provider.name == "deepseek":
            self.piano_panel.configure(text="模拟演奏 · 指令、球色、音序和反馈发给 DeepSeek，原图和音频留在本机")
        ttk.Label(self.piano_panel, textvariable=self.piano_source, wraplength=245).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(4, 0),
        )
        feedback_row = ttk.Frame(self.piano_panel)
        feedback_row.grid(row=1, column=2, columnspan=2, sticky="e", pady=(4, 0))
        ttk.Label(feedback_row, text="首按反馈").pack(side="left")
        self.piano_feedback_select = ttk.Combobox(
            feedback_row, textvariable=self.piano_feedback, values=("漏音", "听音不确定"), width=8,
        )
        self.piano_feedback_select.pack(side="left", padx=(4, 0))
        self.piano_key_select = ttk.Combobox(
            feedback_row, textvariable=self.piano_feedback_key, values=("无", *map(str, KEYS)), width=3,
        )
        self.piano_key_select.pack(side="left", padx=(4, 0))
        self.piano_panel.grid_remove()

        side = ttk.Frame(root, padding=(10, 6, 20, 16))
        side.grid(row=1, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(6, weight=1)
        mode_row = ttk.Frame(side)
        mode_row.grid(row=0, column=0, sticky="ew")
        ttk.Label(mode_row, text="运行模式").pack(side="left")
        self.mode_select = ttk.Combobox(mode_row, textvariable=self.mode, values=list(controllers),
                                        state="readonly", width=17)
        self.mode_select.pack(side="right")
        self.mode_select.bind("<<ComboboxSelected>>", self._change_mode)
        ttk.Label(side, textvariable=self.state, wraplength=360, justify="left").grid(
            row=1, column=0, sticky="w", pady=8,
        )
        buttons = ttk.Frame(side)
        buttons.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        self.state_button = ttk.Button(buttons, text="刷新状态", command=self.read_state)
        self.state_button.pack(side="left")
        self.diagnostics_button = ttk.Button(buttons, text="只读体检", command=self.open_diagnostics)
        self.diagnostics_button.pack(side="left", padx=5)
        self.reset_button = ttk.Button(buttons, text="解除停止", command=self.reset)
        self.reset_button.pack(side="right")
        ttk.Button(buttons, text="中止任务", command=self.stop).pack(side="right", padx=5)
        moves = ttk.Frame(side)
        moves.grid(row=3, column=0, sticky="ew", pady=(2, 10))
        self.move_buttons = []
        for pose in POSES_MM:
            button = ttk.Button(moves, text=POSE_LABELS[pose], width=6, command=lambda p=pose: self.manual(p))
            button.pack(side="left", padx=(0, 5))
            self.move_buttons.append(button)
        ttk.Label(side, text="实机急停使用独立断电装置").grid(row=4, column=0, sticky="w", pady=(0, 8))
        ttk.Label(side, text="工具日志").grid(row=5, column=0, sticky="w", pady=(0, 6))
        self.log = self._text(side, row=6, height=8)
        self._controls()
        self._show_state(self.controller.state())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_timer = self.root.after(60, self.poll)
        self.entry.focus_set()
        self._initial_scan = self.root.after_idle(self.scan)
        prewarm = getattr(provider, "prewarm", None)
        if prewarm is not None:
            Thread(target=prewarm, daemon=True).start()

    @property
    def controller(self):
        return self.controllers[self.mode.get()]

    @staticmethod
    def _text(parent, row, height):
        panel = ttk.Frame(parent)
        panel.grid(row=row, column=0, sticky="nsew")
        bar = ttk.Scrollbar(panel)
        box = tk.Text(panel, wrap="word", height=height, width=36, state="disabled",
                      padx=8, pady=8, yscrollcommand=bar.set, font=("Segoe UI", 10))
        bar.config(command=box.yview)
        bar.pack(side="right", fill="y")
        box.pack(side="left", fill="both", expand=True)
        return box

    @staticmethod
    def _append(widget, text):
        widget.config(state="normal")
        widget.insert("end", text + "\n")
        widget.see("end")
        widget.config(state="disabled")

    def _controls(self):
        ready = not self.active
        def enable(widget, condition):
            widget.state(["!disabled" if condition else "disabled"])
        for widget in (self.entry, self.send_button, self.state_button, self.reset_button,
                       self.mode_select, self.diagnostics_button):
            enable(widget, ready)
        mock = self.mode.get() == "mock"
        preview = self.preview_enabled.get()
        piano = self.piano_enabled.get()
        motion_ready = ready and mock and not self.controller.software_stopped
        for widget in self.move_buttons:
            enable(widget, motion_ready and not preview)
        enable(self.preview_switch, ready and mock)
        enable(self.profile_button, ready and mock and preview)
        enable(self.preview_image, ready and mock and preview)
        enable(self.confirm_button, motion_ready and preview and self.pending_preview is not None)
        enable(self.piano_switch, ready and mock and getattr(self.provider, "supports_piano_demo", False))
        enable(self.ball_button, ready and piano)
        enable(self.piano_entry, ready and piano and self.piano_wav is None and not self.balls)
        enable(self.piano_wav_button, ready and piano)
        enable(self.piano_notes_button, ready and piano and (self.piano_wav is not None or self.balls))
        for widget in (self.piano_feedback_select, self.piano_key_select):
            widget.configure(state="readonly" if ready and piano else "disabled")
        enable(self.scan_button, ready and self.hearing.recorder is not None)
        enable(self.record_button, ready and (not piano or motion_ready)
               and self.mic.get() in self.devices and self.hearing.asr is not None)
        enable(self.speech_switch, ready and self.hearing.tts is not None)
        self.mic.configure(state="readonly" if ready and self.devices else "disabled")

    def _start(self, label, job):
        if self.active:
            return False
        self.active = True
        self.cancel = Event()
        self.status.set(label)
        self._controls()

        def run(cancel):
            try:
                check_cancel(cancel)
                job(cancel)
                check_cancel(cancel)
            except Cancelled:
                self.events.put(("status", "任务已中止"))
            except (AudioUnavailable, ProviderError, RobotError) as error:
                self.events.put(("notice", str(error)))
            except Exception:
                self.events.put(("notice", "当前操作失败，请查看依赖和设备配置。"))
            finally:
                self.events.put(("done", None))

        Thread(target=run, args=(self.cancel,), daemon=True).start()
        return True

    def scan(self):
        if self.hearing.recorder is None:
            self.mic.set("听觉后端尚未接入")
            return
        self._start("正在查找麦克风", lambda _: self.events.put(("devices", self.hearing.recorder.devices())))

    def record(self):
        self._turn(device_id=self.devices.get(self.mic.get()), from_voice=True)

    def send(self):
        if self.active:
            return
        text = self.entry.get().strip()
        if not text or len(text) > MAX_INPUT:
            self.status.set(f"请输入 1–{MAX_INPUT} 个字符")
            return
        if self.piano_enabled.get() and self.controller.software_stopped:
            self.status.set(SOFTWARE_STOP_HINT)
            return
        self.entry.delete(0, "end")
        self._turn(text=text)

    def _turn(self, text=None, device_id=None, from_voice=False):
        if self.active:
            return False
        preview = self.preview_enabled.get() and self.mode.get() == "mock"
        piano = (self.piano_enabled.get() and self.mode.get() == "mock"
                 and getattr(self.provider, "supports_piano_demo", False))
        if piano and self.controller.software_stopped:
            self.status.set(SOFTWARE_STOP_HINT)
            return False
        note_input, wav = self.piano_notes.get(), self.piano_wav
        balls = self.balls
        if balls:
            note_input = ""
        key_value = self.piano_feedback_key.get()
        feedback_key = None if key_value == "无" else int(key_value)
        feedback = self.piano_feedback.get()
        self.pending_preview = None
        registry = Registry(self.controller, self.audit)
        history = list(self.history)
        speak = self.voice_response.get() and self.hearing.tts is not None
        mock_mode = registry.robot.backend.mode == "mock"

        def run(cancel):
            user_text = text
            if from_voice:
                user_text = self.hearing.recognize(
                    device_id, cancel,
                    on_recognition_start=lambda: self.events.put(("phase", "正在识别语音")),
                )
            check_cancel(cancel)
            if not user_text:
                raise AudioUnavailable("没有识别到语音")
            if from_voice:
                self.events.put(("phase", "正在处理"))
            self.events.put(("user", (user_text, from_voice)))
            if piano:
                if wav is not None:
                    self.events.put(("phase", "正在识别琴声"))
                try:
                    heard = (wav_notes(*wav, cancel=cancel) if wav is not None else
                             tuple(map(int, note_input.replace(",", " ").replace("，", " ").split())))
                except ValueError as error:
                    if wav is None:
                        error = ValueError("请输入用空格分隔的 1–7 键号。")
                    self.events.put(("notice", str(error)))
                    self.events.put(("retry_text", user_text))
                    return
                self.events.put(("phase", "正在调度琴键"))
                try:
                    result = run_piano(
                        self.provider, user_text, heard, feedback_key if feedback == "漏音" else None,
                        uncertain_first=feedback_key if feedback == "听音不确定" else None,
                        balls=balls,
                        cancel=cancel, on_step=lambda step: self.events.put(("piano_step", step)),
                    )
                except ValueError as error:
                    self.events.put(("notice", str(error)))
                    self.events.put(("retry_text", user_text))
                    return
                check_cancel(cancel)
                self.events.put(("piano_result", result))
                if result.get("error") and not result["presses"]:
                    self.events.put(("retry_text", user_text))
                if speak:
                    self.hearing.tts.speak(self._piano_summary(result), cancel)
                return
            if preview:
                self.events.put(("phase", "正在生成预览"))
                try:
                    intent, proposal = self.dialogue.ask(user_text, cancel)
                    check_cancel(cancel)
                except ValueError as error:
                    self.events.put(("notice", str(error)))
                else:
                    self.events.put(("preview", (intent, proposal)))
                return
            initial_moves = registry.robot.state()["moves_completed"] if mock_mode else None
            model_failed = False
            try:
                response = Agent(self.provider, registry).run(user_text, cancel, history)
            except ProviderError:
                model_failed = True
                raise
            finally:
                if mock_mode:
                    result = registry.call("robot_state", {}, source="ui")
                    self.events.put(("state", result))
                    if model_failed and initial_moves is not None and result["ok"]:
                        if result["data"]["moves_completed"] == initial_moves:
                            self.events.put(("retry_text", user_text))
                        else:
                            self.events.put(("notice", "已有动作完成，请核对当前位置后再发送剩余指令。"))
            self.events.put(("reply", (user_text, response)))
            check_cancel(cancel)
            if speak:
                self.hearing.tts.speak(response, cancel)

        return self._start("正在录音" if from_voice else "正在处理", run)

    def _toggle_preview(self):
        self.pending_preview = None
        self.dialogue.discard()
        if self.preview_enabled.get():
            self.piano_enabled.set(False)
            self.piano_panel.grid_remove()
            self._append(self.transcript, "工位预演已开启。先试「去左边再去右边」，确认前可说「第二步改成原位」，完成后可说「原路返回」。")
        self._controls()

    def _toggle_piano(self):
        if self.piano_enabled.get():
            self.preview_enabled.set(False)
            self.pending_preview = None
            self.dialogue.discard()
            self.piano_panel.grid()
        else:
            self.piano_panel.grid_remove()
        self._controls()

    def _preview_image(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PNG", "*.png")])
        self.pending_preview = None
        self.dialogue.set_colors(())
        self._controls()
        if not path:
            self._append(self.transcript, "已清除工位预演的球色。")
            return
        try:
            colors = detect(tk.PhotoImage(master=self.root, data=read_png(Path(path)), format="png"))
        except (tk.TclError, ValueError, OSError):
            self._append(self.transcript, "请使用浅色背景、彼此分开的红绿蓝球 PNG。旧球色已清除。")
            return
        self.dialogue.set_colors(colors)
        self._append(self.transcript, "工位预演 · 图片从左到右 " + " ".join(colors)
                     + "。可说「如果红球比蓝球多就去左边，否则去右边」。")

    def _choose_balls(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PNG", "*.png")])
        if not path:
            return
        try:
            colors = detect(tk.PhotoImage(master=self.root, data=read_png(Path(path)), format="png"))
        except (tk.TclError, ValueError, OSError):
            self._use_piano_notes()
            self.status.set("未能识别，已清除图片。请选浅色背景、分开的 1–12 个红绿蓝球 PNG。")
            return
        self.balls = colors
        self.piano_wav = None
        self.piano_source.set("从左到右 · " + " ".join(colors))
        self._controls()

    def _choose_piano_wav(self):
        audio = filedialog.askopenfilename(parent=self.root, title="选择输入琴声",
                                           filetypes=[("WAV 音频", "*.wav")])
        if not audio:
            return
        profile = filedialog.askopenfilename(parent=self.root, title="选择与 WAV 对应的听音模板",
                                             initialdir=PIANO / "config", filetypes=[("听音模板", "*.json")])
        if profile:
            self.balls = ()
            self.piano_wav = (Path(audio), Path(profile))
            self.piano_source.set(f"WAV  {self.piano_wav[0].name}")
            self._controls()

    def _use_piano_notes(self):
        self.balls = ()
        self.piano_wav = None
        self.piano_source.set("输入 1–7 的键号，用空格分隔。")
        self._controls()

    @staticmethod
    def _piano_summary(report):
        presses = report["presses"]
        sounded = sum(item["status"] == "sounded" for item in presses)
        missed = sum(item["status"] == "miss" for item in presses)
        summary = f"模拟按键 {len(presses)} 次，发声 {sounded} 次，漏音 {missed} 次。"
        if "pause" in report:
            return f"{summary}{report['pause']['key']} 号键听音不确定，已暂停。请复核后再开始。"
        return f"{summary}{report['error']}" if "error" in report else summary

    def import_profile(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON", "*.json")])
        if not path:
            return
        self.pending_preview = None
        self.dialogue.discard()
        self._controls()
        try:
            profile = load_profile(Path(path))
        except ValueError as error:
            self.status.set(str(error))
            return
        self.preview_profile = profile
        self.dialogue = Dialogue(self.provider, profile=profile)
        self.preview_position = profile.poses[profile.origin]
        self.status.set(f"已加载工位 · 起点 {POSE_LABELS[profile.origin]}")

    def confirm_preview(self):
        if (self.active or not self.preview_enabled.get() or self.mode.get() != "mock"
                or self.controller.software_stopped or self.pending_preview is None):
            return
        plan, self.pending_preview = self.pending_preview, None
        proposal = self.dialogue.pending
        if proposal is None or proposal.simulation is not plan:
            self._controls()
            return

        def run(cancel):
            try:
                self.dialogue.run_simulation(proposal, cancel,
                    lambda position: self.events.put(("preview_position", position)), simulator=simulate)
            except Cancelled:
                self.events.put(("preview_stopped", None))
                raise
            self.events.put(("preview_result", f"预演完成 · J1–J6（步） {list(plan.waypoints[-1][1])}"))

        self._start("正在预演", run)

    def open_diagnostics(self):
        if self.diagnostics is not None and self.diagnostics.window.winfo_exists():
            self.diagnostics.window.lift()
            return
        self.diagnostics = Diagnostics(self.root, self._capture_diagnostics, self._text)

    def _capture_diagnostics(self, panel):
        backend = self.controller.backend
        ranges, digest = panel.ranges, panel.digest

        def run(cancel):
            report = capture(backend, ranges, digest)
            check_cancel(cancel)
            self.events.put(("diagnostics", report))

        return self._start("正在体检", run)

    def _robot_job(self, name, arguments):
        registry = Registry(self.controller, self.audit)
        self._start("正在读取或执行", lambda cancel: self.events.put(
            ("state", registry.call(name, arguments, source="manual", cancel=cancel)),
        ))

    def read_state(self):
        self._robot_job("robot_state", {})

    def manual(self, pose):
        if self.controller.software_stopped:
            self.status.set(SOFTWARE_STOP_HINT)
            return
        self._robot_job("move_pose", {"pose": pose})

    def _change_mode(self, _):
        self.history.clear()
        self.last_state = None
        self.preview_enabled.set(False)
        self.pending_preview = None
        self.dialogue = Dialogue(self.provider, profile=self.preview_profile)
        self.preview_position = self.dialogue.context.position
        self.piano_enabled.set(False)
        self.piano_panel.grid_remove()
        self._update_title()
        self.state.set(f"{self.mode.get()} · 等待读取")
        self._controls()

    def _update_title(self):
        label = "模拟机械臂" if self.mode.get() == "mock" else "实机只读"
        model = f" · {self.provider.name.upper()}" if self.provider.name != "mock" else ""
        self.root.title(f"Desk JARVIS {__version__}{model} · {label}")

    def _show_state(self, data):
        self.last_state = data
        status = " · 软件停止已锁定" if self.controller.software_stopped else ""
        details = data.get("xyz_mm", data.get("joints", {}))
        if "joints" in data:
            details = "\n".join(
                f"J{j['id']}  {j['position_steps']} 步  {j['voltage_v']:.1f} V  扭矩 {j['torque_register']}"
                for j in details
            )
        else:
            details = "  ".join(f"{axis.upper()} {value} mm" for axis, value in details.items())
        self.state.set(f"{data['mode']}{status}\n{details}")

    def stop(self):
        self.controller.stop()
        self.dialogue.stop()
        self.pending_preview = None
        if self.cancel is not None:
            self.cancel.set()
        if self.last_state is not None:
            self._show_state(self.last_state)
        self._controls()
        self.status.set("已停止新动作")

    def reset(self):
        try:
            self.controller.reset()
            self.dialogue.reset()
        except RobotError as error:
            self.status.set(str(error))
            return
        if self.last_state is not None:
            self._show_state(self.last_state)
        self.status.set("已解除软件停止")
        self.read_state()

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            # Keep robot state updates and discard pending feedback from the cancelled job.
            if self.cancel is not None and self.cancel.is_set() and kind in {
                "user", "reply", "notice", "retry_text", "phase", "preview", "preview_result",
                "diagnostics", "piano_result",
            }:
                continue
            if kind == "done":
                self.active = False
                self.cancel = None
                if self.status.get() in BUSY_STATUSES:
                    self.status.set("就绪")
                self._controls()
                if self.diagnostics is not None and self.diagnostics.window.winfo_exists():
                    if str(self.diagnostics.read_button.cget("state")) == "disabled":
                        self.diagnostics.status.set("本次体检未完成")
                        self.diagnostics.set_busy(False)
            elif kind == "state":
                if value["ok"]:
                    self._show_state(value["data"])
                else:
                    self.status.set(value["error"]["message"])
            elif kind == "devices":
                previous = self.mic.get() if self.mic.get() in self.devices else None
                self.devices = {f"{item.label} [{item.id}]": item.id for item in value}
                self.mic.configure(values=list(self.devices))
                if previous in self.devices:
                    self.mic.set(previous)
                elif self.devices:
                    default = next((i for i, item in enumerate(value) if item.is_default), 0)
                    self.mic.current(default)
                    if previous is not None:
                        self.status.set("原麦克风不可用，已选择当前可用设备")
                else:
                    self.mic.set("未检测到麦克风")
            elif kind == "user":
                user_text, voice = value
                self._append(self.transcript, f"{'语音' if voice else '你'}  {user_text}")
            elif kind == "reply":
                user_text, response = value
                self._append(self.transcript, f"JARVIS [{self.provider.name}]  {response}")
                self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": response}]
                del self.history[:-12]
            elif kind == "piano_step":
                result = value["result"]
                if value["tool"] == "list_balls":
                    feedback = "球色 · " + " ".join(result["left_to_right"])
                elif value["tool"] == "listen_notes":
                    label = "截取到" if "selection" in result else "听到"
                    feedback = f"{label}  {' '.join(map(str, result['notes']))}"
                elif "error" in result:
                    feedback = result["error"]
                else:
                    feedback = " · ".join(f"{press['key']} {PIANO_FEEDBACK_LABELS[press['status']]}"
                                          for press in result["presses"])
                    if "retry_required" in result:
                        feedback += f" · 待补按 {result['retry_required']} 号键"
                    elif "retried_key" in result:
                        feedback = f"已补按 {result['retried_key']} 号键 · {feedback}"
                self._append(self.transcript, f"琴键步骤 · {feedback}")
            elif kind == "piano_result":
                self._append(self.transcript, self._piano_summary(value))
                if "pause" in value:
                    self.status.set("听音不确定 · 需复核")
                elif "model_reply" in value:
                    self._append(self.transcript, f"模型说明  {value['model_reply']}")
            elif kind == "notice":
                self.status.set(value)
                self._append(self.transcript, value)
            elif kind == "preview":
                intent, proposal = value
                self._append(self.transcript, f"JARVIS · {intent.source}  {intent.reason}")
                if intent.kind == "stop":
                    self.stop()
                if proposal is not None:
                    if self.dialogue.pending is proposal:
                        self.pending_preview = proposal.simulation
                    self._append(self.transcript, proposal.simulation.describe())
            elif kind == "preview_position":
                self.preview_position = value
            elif kind == "preview_result":
                self._append(self.transcript, value)
            elif kind == "preview_stopped":
                self._append(self.transcript, f"预演已中止 · J1–J6（步） {list(self.preview_position)}")
            elif kind == "diagnostics":
                if self.diagnostics is not None and self.diagnostics.window.winfo_exists():
                    self.diagnostics.show_report(value)
            elif kind == "retry_text":
                if not self.command_text.get():
                    self.command_text.set(value)
            else:
                self.status.set(value)
        if self.model_status is not None:
            state, error = self.provider.load_status
            detail = f"。{error}。发送新指令时会重试加载。" if error else ""
            text = f"本地模型{state}{detail}"
            if self.model_status.get() != text:
                self.model_status.set(text)
        events = self.audit.snapshot()
        if events and events[-1] is not self.last_event:
            self.last_event = events[-1]
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.configure(state="disabled")
            for event in events[-30:]:
                status = "通过" if event["ok"] else event["code"]
                self._append(self.log, f"{event['tool']}  {status}  {event['elapsed_ms']} ms")
        self._poll_timer = self.root.after(60, self.poll)

    def close(self):
        self.stop()
        self.root.after_cancel(self._poll_timer)
        self.root.after_cancel(self._initial_scan)
        self.root.destroy()
