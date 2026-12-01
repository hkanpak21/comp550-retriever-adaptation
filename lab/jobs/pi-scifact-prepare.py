"""Prepare BEIR SciFact for the Pi runs. See lab/src/pager_pi/prepare.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pager_pi.prepare import main  # noqa: E402

main("scifact")
