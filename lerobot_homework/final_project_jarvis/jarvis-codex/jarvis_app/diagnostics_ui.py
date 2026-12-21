"""Desktop view of the same read-only report used by the CLI."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .preflight import load_ranges, save_report


REPORT_STATUS = {
    "mock_only": "模拟状态。无实体关节读数。",
    "read_failed": "读取失败。",
    "ranges_unchecked": "已读取六轴。尚未核对软件范围。",
    "readings_ok": "本次读数通过检查。",
    "needs_attention": "部分读数需要检查。",
}
ISSUE_LABELS = {
    "voltage_outside_window": "电压超出检查范围",
    "torque_not_off": "扭矩寄存器非零",
    "invalid_internal_limits": "内部限位无效",
    "position_outside_internal_limits": "当前位置超出内部限位",
    "software_range_outside_internal_limits": "软件范围超出内部限位",
    "position_outside_software_range": "当前位置超出软件范围",
}


class Diagnostics:
    def __init__(self, parent, begin, make_text):
        self.window = tk.Toplevel(parent)
        self.window.title("JARVIS 只读体检")
        self.window.minsize(560, 370)
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=1)
        self.begin = begin
        self.report = None
        self.ranges, self.digest = None, None
        self.status = tk.StringVar(master=self.window, value="等待手动读取 · 未选择软件限位")
        ttk.Label(self.window, textvariable=self.status, padding=10, wraplength=530).grid(
            row=0, column=0, sticky="ew",
        )
        self.box = make_text(self.window, row=1, height=12)
        actions = ttk.Frame(self.window, padding=10)
        actions.grid(row=2, column=0, sticky="ew")
        self.select_button = ttk.Button(actions, text="选择软件限位", command=self.select_ranges)
        self.select_button.pack(side="left")
        self.read_button = ttk.Button(actions, text="读取当前模式", command=self.read)
        self.read_button.pack(side="left", padx=6)
        self.save_button = ttk.Button(actions, text="保存 JSON", command=self.save)
        self.save_button.pack(side="right")
        self.set_busy(False)

    def set_busy(self, busy):
        self.select_button.configure(state="disabled" if busy else "normal")
        self.read_button.configure(state="disabled" if busy else "normal")
        self.save_button.configure(state="normal" if self.report is not None and not busy else "disabled")

    def _replace(self, text):
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        self.box.insert("end", text)
        self.box.configure(state="disabled")

    def select_ranges(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("JSON", "*.json")])
        if not path:
            return
        self.ranges, self.digest = None, None
        self.report = None
        self._replace("")
        self.set_busy(False)
        try:
            self.ranges, self.digest = load_ranges(Path(path))
        except ValueError as error:
            self.status.set(str(error))
            return
        self.status.set("已加载软件限位 · 等待重新读取")

    def read(self):
        if self.begin(self):
            self.report = None
            self._replace("")
            self.status.set("正在读取 · 本操作只读")
            self.set_busy(True)

    def show_report(self, report):
        self.report = report
        self.status.set(REPORT_STATUS[report["status"]])
        rows = [f"模式  {report['mode']}"]
        if "port" in report:
            rows.append(f"端口  {report['port']}")
        if "error" in report:
            error = report["error"]
            rows.append(f"{error['code']}  {error['message']}")
        snapshot = report.get("snapshot", {})
        if "xyz_mm" in snapshot:
            rows.append("  ".join(f"{axis.upper()} {value} mm" for axis, value in snapshot["xyz_mm"].items()))
        if "joints" in snapshot:
            low_v, high_v = report["voltage_window_v"]
            rows.extend(("", f"电压检查范围  {low_v}–{high_v} V", "位置与限位单位为步。"))
            software = report.get("software_ranges_steps", {})
            for joint in snapshot["joints"]:
                joint_id = joint["id"]
                low, high = joint["internal_limits_steps"]
                soft = software.get(joint_id)
                soft_range = f"  软件 {soft[0]}–{soft[1]}" if soft else ""
                rows.append(f"J{joint_id}  位置 {joint['position_steps']}  {joint['voltage_v']:.1f} V"
                            f"  扭矩 {joint['torque_register']}  内部 {low}–{high}{soft_range}")
            for issue in report["issues"]:
                code = issue["code"]
                rows.append(f"J{issue['joint_id']}  {ISSUE_LABELS.get(code, code)}")
        self._replace("\n".join(rows))
        self.set_busy(False)

    def save(self):
        if self.report is None:
            return
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            save_report(Path(path), self.report)
        except ValueError as error:
            self.status.set(str(error))
            return
        self.status.set("已保存只读报告")
