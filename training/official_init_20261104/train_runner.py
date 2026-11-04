"""Use the existing durable runner, retaining process identity and exit files."""
from pathlib import Path
import runpy

E = Path(__file__).resolve().parents[2]
runpy.run_path(str(E/'training/craft_20261031/train_runner.py'), run_name='__main__')
