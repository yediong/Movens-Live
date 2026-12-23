from pathlib import Path
import sys

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base / "runner")]
