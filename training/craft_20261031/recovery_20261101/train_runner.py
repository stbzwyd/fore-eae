"""Reuse the original durable exit runner without modifying its source."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/'train_runner.py'), run_name='__main__')
