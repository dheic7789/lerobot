"""Opt-in local snapshot with bounded capture time and no persistent photo."""
import base64
import json
from pathlib import Path
import sys

from .audio.process import run_text_process
from .balls import validate_png
from .hearing import AudioUnavailable
from .robot import check_cancel
from .strict_json import decode


ERRORS = {
    "dependency":"拍照需要可选的 OpenCV，请在项目目录运行 scripts/setup.ps1 -Camera。也可导入 PNG。",
    "unavailable":"无法打开指定相机。请核对编号、相机权限和占用情况。",
    "empty":"没有读取到画面。请检查光线或重试。",
    "format":"无法处理这张照片。",
}


def snapshot(index, cancel):
    if type(index) is not int or not 0<=index<=99:
        raise ValueError("请选择相机编号 0–99，不会自动探测。")
    check_cancel(cancel)
    worker = Path(__file__).with_name("camera_worker.py")
    try:
        text = run_text_process([sys.executable,"-I","-B","-X","utf8",str(worker)],
                                json.dumps({"camera_index":index}),cancel,12,"本地单张拍照")
        check_cancel(cancel)
        if len(text)>3*1024*1024:
            raise ValueError
        result = decode(text)
        if not isinstance(result,dict):
            raise ValueError
    except AudioUnavailable:
        raise ValueError("相机进程不可用或超时，请检查设备。") from None
    except (ValueError,RecursionError):
        raise ValueError("单张拍照未得到有效结果。") from None
    if set(result)=={"error"} and isinstance(result["error"],str):
        raise ValueError(ERRORS.get(result["error"],ERRORS["unavailable"]))
    if set(result)!={"png"} or not isinstance(result["png"],str):
        raise ValueError("相机响应格式无效。")
    try:
        raw = base64.b64decode(result["png"],validate=True)
        validate_png(raw)
        return raw
    except ValueError:
        raise ValueError("单张拍照未得到有效 PNG 画面。") from None
