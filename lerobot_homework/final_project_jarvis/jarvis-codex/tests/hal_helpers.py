"""Shared offline fakes for the JARVIS hardware / hearing / UI unittest suite.

Every helper in this module is deterministic and side-effect free: no real
serial port, microphone, camera, network or model endpoint is ever touched.
Temporary directories are created under ``<repo>/runtime`` (the system %TEMP%
area is not reliably writable under the DSH sandbox) and are removed again by
the tests through :class:`TempDir`.

Environment pitfall (verified on this machine, Python 3.13.7 / Windows):
``os.mkdir(path, 0o700)`` - and therefore ``tempfile.mkdtemp``, which always
passes ``0o700`` - creates a directory whose ACL locks the confined process out:
neither child creation nor deletion works afterwards, which also pollutes the
repository with undeletable directories.  :func:`make_temp_dir` therefore keeps
using ``tempfile.mkdtemp`` but temporarily patches ``os.mkdir`` to ignore the
mode, then verifies that the directory is actually writable.  Every directory
created this way can be removed again with ``shutil.rmtree`` in teardown.
"""

from __future__ import annotations

import ast
import contextlib
import os
import shutil
import sys
import tempfile
import types
import uuid
from pathlib import Path
from threading import Event
from time import monotonic, sleep

REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / "runtime"
JARVIS_APP = REPO / "jarvis_app"
TESTS = REPO / "tests"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_MISSING = object()
_REAL_MKDIR = os.mkdir


# ---------------------------------------------------------------------------
# Temporary directories
# ---------------------------------------------------------------------------
def _mkdir_ignoring_mode(path, mode=0o777, *, dir_fd=None):
    """``os.mkdir`` stand-in that drops the (broken on Windows) mode argument."""
    if dir_fd is not None:
        return _REAL_MKDIR(path, dir_fd=dir_fd)
    return _REAL_MKDIR(path)


def make_temp_dir(prefix="hal-test"):
    """Create a unique, writable and removable directory under ``<repo>/runtime``.

    Uses ``tempfile.mkdtemp`` as required, but temporarily patches ``os.mkdir``
    so the hard-coded ``0o700`` mode is ignored (see module docstring).  The
    patch is restored immediately and is only active before any worker thread of
    the test suite is started.  A marker file verifies writability so a broken
    directory can never be returned silently.
    """
    RUNTIME.mkdir(parents=True, exist_ok=True)
    saved_mkdir = os.mkdir
    os.mkdir = _mkdir_ignoring_mode
    try:
        directory = Path(tempfile.mkdtemp(dir=str(RUNTIME), prefix=f"{prefix}-"))
    finally:
        os.mkdir = saved_mkdir
    marker = directory / ".hal-writable-check"
    marker.write_text("ok", encoding="utf-8")
    marker.unlink()
    return directory


def remove_temp_dir(path):
    """Remove a temporary directory and report whether it is really gone."""
    path = Path(path)
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    return not path.exists()


class TempDir:
    """Context manager returning an auto-cleaned directory inside ``runtime/``."""

    def __init__(self, prefix="hal-test"):
        self.path = make_temp_dir(prefix)

    def __enter__(self):
        return self.path

    def __exit__(self, *exc_info):
        if not remove_temp_dir(self.path):
            raise RuntimeError(f"temporary directory could not be removed: {self.path}")
        return False


# ---------------------------------------------------------------------------
# sys.modules / environment patching
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def patched_modules(mapping):
    """Temporarily replace entries in ``sys.modules`` and restore them."""
    saved = {name: sys.modules.get(name, _MISSING) for name in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class _MissingModuleFinder:
    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            raise ModuleNotFoundError(f"{fullname} blocked for tests", name=fullname)
        return None


@contextlib.contextmanager
def simulated_missing_module(name):
    """Make ``import <name>`` raise ``ModuleNotFoundError`` with ``.name == name``.

    Used to exercise the documented fallback of ``jarvis_app.hearing.load_hearing``
    even after a real ``jarvis_app.audio`` package lands in the repository.
    """
    saved = sys.modules.pop(name, _MISSING)
    finder = _MissingModuleFinder(name)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        try:
            sys.meta_path.remove(finder)
        except ValueError:
            pass
        if saved is not _MISSING:
            sys.modules[name] = saved


@contextlib.contextmanager
def patched_env(name, value=None):
    """Temporarily set (or remove, when ``value is None``) one environment variable."""
    saved = os.environ.get(name, _MISSING)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if saved is _MISSING:
            os.environ.pop(name, None)
        else:
            os.environ[name] = saved


# ---------------------------------------------------------------------------
# Fake legacy SCS215 driver ("期末作业-弹钢琴/common.py" contract)
# ---------------------------------------------------------------------------
_DRIVER_TEMPLATE = '''"""Fake read-only SCS215 driver used by offline tests.

Mirrors the two things jarvis_app.robot.RealRobot relies on:
  * ``arm_lib.BAUDRATE``
  * ``_read_register(bus, servo_id, address, length)``
It records every read into the injected probe module and never writes a frame.
"""


class arm_lib:
    BAUDRATE = %(baudrate)d


def _read_register(bus, servo_id, address, length):
    import %(probe)s as _probe

    _probe.READS.append((servo_id, address, length))
    missing = %(missing)r
    if missing is not None and (servo_id, address) == missing:
        return None
    return {2: b"\\x02\\x00", 1: b"\\x30", 4: b"\\x00\\x00\\x03\\xff"}[length]
'''


def new_probe_module():
    """Return a throw-away module recording fake driver register reads."""
    module = types.ModuleType(f"_hal_probe_{uuid.uuid4().hex}")
    module.READS = []
    return module


def write_fake_driver(directory, probe, *, baudrate=1000000, missing=None):
    """Write a fake ``common.py`` into ``directory``; returns the directory.

    ``missing`` is ``None`` or a ``(servo_id, address)`` pair for which the fake
    driver returns ``None`` (simulating an incomplete telemetry reply).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = _DRIVER_TEMPLATE % {
        "baudrate": baudrate,
        "probe": probe.__name__,
        "missing": missing,
    }
    (directory / "common.py").write_text(source, encoding="utf-8")
    return directory


def fake_serial_module(*, open_error=None):
    """Return an in-memory stand-in for ``pyserial``.

    The fake records open ports / writes / flushes / reads so tests can prove
    that the JARVIS read-only path never writes to a bus.  ``open_error`` (an
    exception instance) makes ``Serial(...)`` fail like a closed COM port.
    """
    module = types.ModuleType("serial")

    class FakeSerial:
        opened = []
        instances = []

        def __init__(self, port, baudrate, timeout=None, write_timeout=None):
            if open_error is not None:
                raise open_error
            self.port = port
            self.baudrate = baudrate
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.writes = []
            self.write_packets = []
            self.reads = []
            self.reset_calls = 0
            self.flush_calls = 0
            self.closed = False
            FakeSerial.opened.append((port, baudrate))
            FakeSerial.instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            self.closed = True
            return False

        def write(self, data):
            self.writes.append(data)
            return len(data)

        def write_packet(self, *args, **kwargs):
            self.write_packets.append((args, kwargs))

        def read(self, size=1):
            self.reads.append(size)
            return b""

        def reset_input_buffer(self):
            self.reset_calls += 1

        def flush(self):
            self.flush_calls += 1

    module.Serial = FakeSerial
    module.FakeSerial = FakeSerial
    return module


# ---------------------------------------------------------------------------
# Fake hearing stack
# ---------------------------------------------------------------------------
class FakeRecorder:
    def __init__(self, devices=(), clip=None, error=None):
        self._devices = list(devices)
        self.clip = clip
        self.error = error
        self.record_calls = []
        self.device_calls = 0

    def devices(self):
        self.device_calls += 1
        return list(self._devices)

    def record(self, device_id, cancel):
        self.record_calls.append((device_id, cancel))
        if self.error is not None:
            raise self.error
        return self.clip


class FakeASR:
    def __init__(self, text="", error=None):
        self.text = text
        self.error = error
        self.calls = []

    def transcribe(self, clip, cancel):
        self.calls.append((clip, cancel))
        if self.error is not None:
            raise self.error
        return self.text


class FakeTTS:
    def __init__(self, error=None):
        self.error = error
        self.spoken = []

    def speak(self, text, cancel):
        self.spoken.append((text, cancel))
        if self.error is not None:
            raise self.error


# ---------------------------------------------------------------------------
# Fake robot backends
# ---------------------------------------------------------------------------
class GatedMockBackend:
    """Mock-mode backend whose ``move`` blocks until the test releases it.

    Lets lock/stop/cancel tests control timing with events instead of sleeps.
    """

    mode = "mock"

    def __init__(self, timeout=5.0):
        from jarvis_app.robot import POSES_MM, WORKSPACE_MM

        self.entered = Event()
        self.release = Event()
        self.timeout = timeout
        self._poses = POSES_MM
        self._axes = WORKSPACE_MM
        self.xyz = POSES_MM["home"]
        self.moves = 0
        self.cancel_seen = None

    def state(self):
        return {
            "mode": self.mode,
            "frame": "mock_base",
            "xyz_mm": dict(zip(self._axes, self.xyz)),
            "moves_completed": self.moves,
        }

    def move(self, target, cancel):
        from jarvis_app.robot import Cancelled

        self.entered.set()
        if not self.release.wait(self.timeout):
            raise RuntimeError("test gate timed out")
        self.cancel_seen = cancel
        if cancel.is_set():
            raise Cancelled()
        self.xyz = target
        self.moves += 1
        return self.state()


class FakeRealBackend:
    """Read-only real-mode backend; moving always fails with ``real_disabled``."""

    mode = "real_read_only"

    def __init__(self):
        self.move_calls = []
        self.joints = [
            {
                "id": joint,
                "position_steps": 500 + joint,
                "voltage_v": 6.0,
                "torque_register": joint,
                "internal_limits_steps": [0, 1023],
            }
            for joint in range(1, 7)
        ]

    def state(self):
        return {"mode": self.mode, "joints": [dict(joint) for joint in self.joints]}

    def move(self, target, cancel):
        from jarvis_app.robot import RobotError

        self.move_calls.append((tuple(target), cancel))
        raise RobotError("real_disabled", "实机适配仅开放只读体检")


# ---------------------------------------------------------------------------
# Tk pumping helpers (manual event-loop driving; no mainloop)
# ---------------------------------------------------------------------------
def pump_tk_for(root, seconds=0.2, interval=0.01):
    """Drive Tk events for a bounded wall-clock duration."""
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        root.update()
        sleep(interval)


def pump_tk_until(root, predicate, timeout=10.0, interval=0.01):
    """Drive Tk events until ``predicate()`` is true or ``timeout`` elapses."""
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        root.update()
        if predicate():
            return True
        sleep(interval)
    root.update()
    return bool(predicate())


# ---------------------------------------------------------------------------
# AST helpers (static evidence for the isolation tests)
# ---------------------------------------------------------------------------
def parse_module(relative_path):
    """Parse a file inside the repository and return its AST."""
    return ast.parse((REPO / relative_path).read_text(encoding="utf-8"), filename=str(relative_path))


def class_method(tree, class_name, method_name):
    """Return the ``ast.FunctionDef`` node of ``class_name.method_name`` (or None)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    return None


def function_node(tree, function_name):
    """Return a module-level ``ast.FunctionDef`` node by name (or None)."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return node
    return None


def called_names(node):
    """Set of called function names inside ``node`` (attributes use the bare attr name)."""
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            function = child.func
            if isinstance(function, ast.Name):
                names.add(function.id)
            elif isinstance(function, ast.Attribute):
                names.add(function.attr)
    return names


def imported_names(tree):
    """Set of module names imported by an AST (``import x`` / ``from y import z``)."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def call_argument_constants(call_node, position):
    """Constants used as the ``position``-th positional argument of a call."""
    constants = set()
    for child in ast.walk(call_node):
        if isinstance(child, ast.Call) and len(child.args) > position:
            argument = child.args[position]
            if isinstance(argument, ast.Constant):
                constants.add(argument.value)
    return constants
