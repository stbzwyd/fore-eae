"""Reuse the durable runner; the trainer and its GPU leases survive CPU reloads."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root/'training/craft_20261031/train_runner.py'), run_name='__main__')
