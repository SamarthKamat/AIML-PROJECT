import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
(ROOT / "backend" / "instance").mkdir(parents=True, exist_ok=True)  # gitignored folder: create it so a fresh clone works
os.environ.setdefault("DATABASE_URL", f"sqlite:///{ROOT / 'backend' / 'instance' / 'test_scbb.db'}")
