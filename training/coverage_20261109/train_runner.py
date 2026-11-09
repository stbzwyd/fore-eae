"""Reuse durable exit and inherited GPU leases without editing frozen trainer."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/'craft_20261031/train_runner.py'), run_name='__main__')
