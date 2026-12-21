"""Start plane_teach with the Windows system Python 3.13 and local venv packages."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

if __name__ == "__main__":
    from jarvis_app.plane_teach import main
    raise SystemExit(main())
