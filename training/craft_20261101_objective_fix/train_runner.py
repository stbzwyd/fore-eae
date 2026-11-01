"""Reuse the durable trainer exit protocol without editing existing code."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(ROOT/'training/craft_20261031/train_runner.py'),run_name='__main__')
