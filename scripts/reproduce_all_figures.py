"""Regenerate all 4 main figures and 13 Extended Data / Supplementary figures locally from source_data/."""
from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
for sc in ["main_figures_v26_en.py", "supp_figures_v26_en.py"]:
    rc = subprocess.call([sys.executable, str(ROOT / "manuscript_scripts" / sc)])
    if rc != 0:
        sys.exit(rc)
