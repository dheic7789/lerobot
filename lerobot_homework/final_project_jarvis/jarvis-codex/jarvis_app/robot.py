"""机器人适配与独立于语音和模型的运动停止闸。"""

import importlib.util
import os
import re
from pathlib import Path
from threading import Event, Lock
from typing import Protocol


class RobotError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Cancelled(RobotError):
    def __init__(self):
        super().__init__("stopped", "任务已中止")


def check_cancel(cancel: Event):
    if cancel.is_set():
        raise Cancelled()


SOFTWARE_STOP_HINT = "软件停止已锁定。请解除停止后重新发送指令。"


WORKSPACE_MM = {"x": (100, 260), "y": (-120, 120), "z": (30, 180)}
POSES_MM = {
    "home": (165, 0, 120),
    "left": (175, 70, 110),
    "right": (175, -70, 110),
    "ready": (205, 0, 100),
}


class Robot(Protocol):
    mode: str

    def state(self) -> dict: ...
    def move(self, target: tuple[int, int, int], cancel: Event) -> dict: ...


class MockRobot:
    mode = "mock"

    def __init__(self, delay=0.18):
        self.xyz = POSES_MM["home"]
        self.moves = 0
        self.delay = delay

    def state(self):
        return {
            "mode": self.mode,
            "frame": "mock_base",
            "xyz_mm": dict(zip(WORKSPACE_MM, self.xyz)),
            "moves_completed": self.moves,
        }

    def move(self, target, cancel):
        cancel.wait(self.delay)
        check_cancel(cancel)
        self.xyz = target
        self.moves += 1
        return self.state()


class ScsReader:
    """Read SCS frames without discarding valid telemetry on status bit 0."""

    def __init__(self, arm_lib):
        self.arm_lib = arm_lib
        self.voltage_warnings = {}

    def _read_register(self, bus, joint, address, length):
        request = self.arm_lib.make_frame(joint, 0x02, [address, length])
        bus.reset_input_buffer()
        if bus.write(request) != len(request):
            raise RobotError("commission_io", f"J{joint} 读取请求未完整写入。")
        reply = bus.read(length + 6)
        return self.payload(reply, joint, address, length)

    def payload(self, reply, joint, address, length):
        if (len(reply) != length + 6 or reply[:2] != b"\xff\xff"
                or reply[2] != joint or reply[3] != length + 2
                or sum(reply[2:]) & 255 != 255):
            raise RobotError("telemetry_missing", f"J{joint} 寄存器 0x{address:02X} 响应帧无效。")
        status = reply[4]
        if status & ~0x01:
            raise RobotError("servo_status", f"J{joint} 寄存器 0x{address:02X} 硬件状态 0x{status:02X}。")
        if status:
            self.voltage_warnings[joint] = self.voltage_warnings.get(joint, 0) + 1
        return reply[5:-1]


class RealRobot:
    """通过原有 SCS215 严格只读接口诊断指定 COM。"""

    mode = "real_read_only"

    def __init__(self, port, driver_dir=None):
        if not isinstance(port, str) or not re.fullmatch(r"COM[1-9][0-9]*", port, re.I):
            raise ValueError("需要显式指定 COM 端口，例如 COM5")
        self.port = port.upper()
        configured = os.environ.get("JARVIS_LEGACY_ROBOT_DIR")
        if driver_dir is not None:
            self.driver_dir = Path(driver_dir)
        elif configured:
            self.driver_dir = Path(configured)
        else:
            self.driver_dir = next(
                (parent / "期末作业-弹钢琴" for parent in Path(__file__).resolve().parents
                 if (parent / "期末作业-弹钢琴" / "common.py").is_file()),
                Path(__file__).resolve().parents[2] / "期末作业-弹钢琴",
            )

    def _dependencies(self):
        import serial

        path = self.driver_dir / "common.py"
        spec = importlib.util.spec_from_file_location("jarvis_piano_common", path)
        if spec is None or spec.loader is None:
            raise ImportError("找不到钢琴总线模块")
        common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(common)
        return serial, common

    def state(self):
        try:
            serial, common = self._dependencies()
            if hasattr(common.arm_lib, "make_frame"):
                common = ScsReader(common.arm_lib)
            joints = []
            with serial.Serial(self.port, common.arm_lib.BAUDRATE, timeout=0.12, write_timeout=0.12) as bus:
                for joint in range(1, 7):
                    position = common._read_register(bus, joint, 0x38, 2)
                    voltage = common._read_register(bus, joint, 0x3E, 1)
                    torque = common._read_register(bus, joint, 0x28, 1)
                    limits = common._read_register(bus, joint, 0x09, 4)
                    if any(value is None for value in (position, voltage, torque, limits)):
                        raise RobotError("telemetry_missing", f"关节 {joint} 回读不完整")
                    joints.append({
                        "id": joint,
                        "position_steps": int.from_bytes(position, "big"),
                        "voltage_v": voltage[0] / 10,
                        "torque_register": torque[0],
                        "internal_limits_steps": [
                            int.from_bytes(limits[:2], "big"), int.from_bytes(limits[2:], "big")
                        ],
                    })
            state = {"mode": self.mode, "joints": joints}
            if getattr(common, "voltage_warnings", None):
                state["voltage_warning_frames"] = dict(common.voltage_warnings)
            return state
        except (ImportError, OSError) as error:
            raise RobotError("real_io", "实机驱动或指定串口不可用") from error

    def move(self, target, cancel):
        raise RobotError("real_disabled", "当前实机适配仅开放只读体检")


class RobotControl:
    def __init__(self, backend: Robot):
        self.backend = backend
        self._stop = Event()
        self._lock = Lock()
        self._cancel_lock = Lock()
        self._active_cancel = None

    @property
    def software_stopped(self):
        return self._stop.is_set()

    def stop(self):
        with self._cancel_lock:
            self._stop.set()
            if self._active_cancel is not None:
                self._active_cancel.set()

    def reset(self):
        if not self._lock.acquire(blocking=False):
            raise RobotError("busy", "等待当前操作结束后再解除停止")
        try:
            with self._cancel_lock:
                self._stop.clear()
        finally:
            self._lock.release()

    def state(self):
        with self._lock:
            return {**self.backend.state(), "software_stop": self.software_stopped}

    def move(self, target, *, cancel: Event | None = None, expected_xyz=None):
        with self._lock:
            check_cancel(self._stop)
            if len(target) != len(WORKSPACE_MM):
                raise RobotError("invalid_arguments", "目标必须包含 X、Y、Z 三个坐标")
            for axis, value in zip(WORKSPACE_MM, target, strict=True):
                low, high = WORKSPACE_MM[axis]
                if type(value) is not int or not low <= value <= high:
                    raise RobotError("workspace", f"{axis} 超出模拟工作空间 {low}–{high} mm")
            signal = cancel if cancel is not None else self._stop
            check_cancel(signal)
            if expected_xyz is not None and self.backend.state()["xyz_mm"] != expected_xyz:
                raise RobotError("state_changed", "位置已变化，请重新发送指令以核对条件")
            # Register with the same lock used by stop() so a stop cannot miss this move.
            with self._cancel_lock:
                check_cancel(self._stop)
                check_cancel(signal)
                self._active_cancel = cancel
            try:
                return self.backend.move(target, signal)
            finally:
                with self._cancel_lock:
                    self._active_cancel = None
