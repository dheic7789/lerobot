"""One user-triggered Windows Camera photo. Never enumerate the user's photos."""
import ctypes as ct
from ctypes import wintypes as wt
import os
from pathlib import Path
import stat
import struct
import time
from uuid import UUID

from .robot import check_cancel


def camera_roll():
    folder = UUID("ab5fb87b-7ce2-4f83-915d-550846c9537b")
    value = wt.LPWSTR()
    hr = ct.windll.shell32.SHGetKnownFolderPath(folder.bytes_le, 0, None, ct.byref(value))
    if hr:
        raise ValueError("未找到系统相机胶卷。")
    try:
        return Path(value.value)
    finally:
        ct.windll.ole32.CoTaskMemFree(value)


class _Overlapped(ct.Structure):
    _fields_ = [("internal", ct.c_size_t), ("high", ct.c_size_t),
                ("offset", wt.DWORD), ("offset_high", wt.DWORD), ("event", wt.HANDLE)]


def _new_names(data):
    offset = 0
    while offset + 12 <= len(data):
        step, action, size = struct.unpack_from("<III", data, offset)
        name = data[offset+12:offset+12+size].decode("utf-16-le", errors="replace")
        # FILE_ACTION_ADDED or FILE_ACTION_RENAMED_NEW_NAME, not a modification.
        if (action in (1, 5) and name.upper().startswith("WIN_") and
                not any(c in name for c in "/\\:") and
                name.lower().endswith((".jpg", ".jpeg", ".png"))):
            yield name
        if step < 12:
            break
        offset += step


def _arrivals(folder, launch, cancel, deadline):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = wt.HANDLE
    # FILE_LIST_DIRECTORY, share read/write/delete, OPEN_EXISTING, backup semantics + overlapped.
    handle = wt.HANDLE(create(str(folder), 1, 7, None, 3, 0x42000000, None))
    if handle.value == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    buf = ct.create_string_buffer(8192)
    op = _Overlapped()
    nr = wt.DWORD()
    try:
        while time.monotonic() < deadline:
            check_cancel(cancel)
            if not kernel.ReadDirectoryChangesW(handle, buf, len(buf), False, 1, None,
                                                ct.byref(op), None):
                raise ct.WinError(ct.get_last_error())
            try:
                if launch:
                    launch()
                    launch = None
                while kernel.WaitForSingleObject(handle, 100) == 258:
                    check_cancel(cancel)
                    if time.monotonic() >= deadline:
                        return
                if not kernel.GetOverlappedResult(handle, ct.byref(op), ct.byref(nr), False):
                    raise ct.WinError(ct.get_last_error())
            finally:
                kernel.CancelIoEx(handle, ct.byref(op))
                kernel.GetOverlappedResult(handle, ct.byref(op), ct.byref(nr), True)
            yield from _new_names(buf.raw[:nr.value])
    finally:
        kernel.CloseHandle(handle)


def next_photo(cancel, *, folder=None, launch=None, timeout=60):
    """Listen from before launch until the first new Windows Camera still is complete."""
    check_cancel(cancel)
    if folder is None:
        folder = camera_roll()
    if launch is None:
        launch = lambda: os.startfile("microsoft.windows.camera:")
    start = time.time_ns()
    deadline = time.monotonic() + timeout
    changes = _arrivals(folder, launch, cancel, deadline)
    try:
        for name in changes:
            path = folder / name
            previous = None
            while time.monotonic() < deadline:
                check_cancel(cancel)
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    break
                if (not stat.S_ISREG(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                        or info.st_birthtime_ns < start or info.st_mtime_ns < start or info.st_nlink != 1):
                    break
                current = (info.st_size, info.st_mtime_ns)
                if info.st_size > 0 and previous == current:
                    return path
                previous = current
                cancel.wait(.25)
    except OSError:
        raise ValueError("未能接收系统相机的照片，可按 Ctrl + 回车重拍。") from None
    finally:
        changes.close()
    raise ValueError("未收到新照片，可按 Ctrl + 回车重拍。")
