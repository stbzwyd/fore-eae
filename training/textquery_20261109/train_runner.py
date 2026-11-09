"""Use the existing durable trainer and inherited GPU/job leases unchanged."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/'craft_20261031/train_runner.py'),run_name='__main__')
