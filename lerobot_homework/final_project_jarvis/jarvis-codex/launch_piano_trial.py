"""P4 checks the current rig before opening the supervised single-key window."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))


def main():
    from jarvis_app.plane_map import DEFAULT_PLANE_RIG_PATH, load_visual_plane
    book = load_visual_plane()
    ref = book.piano_ref
    if not ref or (ref.left.key, ref.right.key) != (1, 8):
        print("实体琴未就绪。请在 P1 第④栏识别 8 键，采集第 1、8 键的 UP 和 DOWN 并保存。")
        print("未启动相机或串口。P3 可使用电脑钢琴。")
        return 1
    if sys.argv[1:] == ["--dry-run"]:
        from jarvis_app.plane_teach import _run_offline_dry_run
        from jarvis_app.fixed_rig import DEFAULT_RANGES
        _run_offline_dry_run(DEFAULT_PLANE_RIG_PATH, DEFAULT_RANGES, "key1")
        return 0
    if sys.argv[1:]:
        raise SystemExit("仅支持 --dry-run 或交互验收")
    print("先完成只读体检和最小关节测试，确认空爪、供电、支撑、按键净空与断电方法。")
    key = input("实机单键验收，输入 1 至 8 中的一个键号，直接回车退出  ").strip()
    if key not in tuple("12345678"):
        return 0
    from jarvis_app.chess_desk import main as desk
    return desk(["--plane-rig", str(DEFAULT_PLANE_RIG_PATH), "--plane-mode", "key"+key,
                 "--port", book.port, "--confirm", "--accept-goal-write-enable"])


if __name__ == "__main__":
    raise SystemExit(main())
