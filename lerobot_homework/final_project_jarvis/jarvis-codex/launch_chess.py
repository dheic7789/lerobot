"""Start with the Windows system interpreter and reuse the course's local packages."""
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
# Keep the installed OpenCV. Only look here for missing packages such as sounddevice.
sys.path.insert(0, str(ROOT / "vendor"))

if __name__=="__main__":
    from jarvis_app.chess_desk import main
    main()
