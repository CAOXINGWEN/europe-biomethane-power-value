"""Portable clean-room verification entrypoint: runs 24-zone & 46-zone HiGHS LP replays and full numerical QA."""
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
rc = subprocess.call([sys.executable, str(ROOT / "manuscript_scripts/qa_v26_en.py")])
sys.exit(rc)
