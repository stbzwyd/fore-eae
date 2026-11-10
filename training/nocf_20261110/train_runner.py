"""Reuse durable exit receipt and inherited leases without trainer changes."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/'craft_20261031/train_runner.py'),run_name='__main__')
