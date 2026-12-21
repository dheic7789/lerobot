"""Fail closed on ambiguous JSON in motion inputs and model tool calls."""
import json


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("含重复 JSON 字段。")
    return result


def _invalid(_):
    raise ValueError("JSON 数值无效。")


def decode(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)


def read_config(path):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("配置超过 64 KiB。")
    try:
        return decode(raw.decode("utf-8-sig")), raw
    except (UnicodeError, RecursionError, json.JSONDecodeError) as error:
        raise ValueError("文件不是有效的 UTF-8 JSON。") from error
