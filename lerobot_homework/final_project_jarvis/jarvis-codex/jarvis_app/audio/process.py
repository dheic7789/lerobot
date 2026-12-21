"""Run a local speech worker with bounded duration and cancellable input."""

import os
import subprocess
import time

from jarvis_app.hearing import AudioUnavailable, check_cancel


def run_text_process(command, input_text, cancel, timeout, service, *, values=None, cwd=None):
    check_cancel(cancel)
    system_names = ("SystemRoot", "WINDIR", "TEMP", "TMP", "LOCALAPPDATA", "APPDATA", "USERPROFILE")
    env = {name: os.environ[name] for name in system_names if name in os.environ}
    if os.name == "nt":
        system_root = env.get("SystemRoot", r"C:\Windows")
        env["PATH"] = os.pathsep.join((os.path.join(system_root, "System32"), system_root))
    else:
        env["PATH"] = os.defpath
    if values:
        env.update(values)
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", env=env, cwd=cwd,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        raise AudioUnavailable(f"无法启动{service}") from None
    try:
        deadline = time.monotonic() + timeout
        pending_input = input_text
        while True:
            check_cancel(cancel)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AudioUnavailable(f"{service}处理超时")
            try:
                output, _ = process.communicate(pending_input, timeout=min(remaining, 0.1))
            except subprocess.TimeoutExpired:
                pending_input = None
                continue
            check_cancel(cancel)
            if process.returncode:
                raise AudioUnavailable(f"{service}失败，请检查语言包、语音模型或音频设备")
            return output
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
