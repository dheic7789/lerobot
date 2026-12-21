"""Private Windows speech subprocess runner."""

import os
from pathlib import Path
from threading import Event

from .process import run_text_process


def run_speech(script: str, values: dict[str, str], input_text: str, cancel: Event, timeout: float) -> str:
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    powershell = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    preamble = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::InputEncoding = [Text.UTF8Encoding]::new($false); "
        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
        "Add-Type -AssemblyName System.Speech; "
    )
    return run_text_process(
        [str(powershell), "-NoProfile", "-NonInteractive", "-Command", preamble + script],
        input_text, cancel, timeout, "Windows 本地语音服务", values=values,
    )
