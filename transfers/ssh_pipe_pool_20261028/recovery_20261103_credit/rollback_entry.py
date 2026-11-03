#!/usr/bin/python3
"""Restore the previous CLI entry only; no process or connection is signalled."""
from pathlib import Path
import json, os
here = Path(__file__).resolve().parent
old = json.loads((here / "PREVIOUS_ENTRY.json").read_text())
entry = Path(old["path"])
if entry.resolve() != here / "fore_remote_router.py":
    raise RuntimeError("CLI entry changed again; refusing to replace it")
tmp = entry.with_name(entry.name + ".rollback-20261103")
if tmp.exists() or tmp.is_symlink():
    raise RuntimeError("Rollback temporary entry already exists")
tmp.symlink_to(old["symlink_target"])
os.replace(tmp, entry)
print("Old CLI entry restored; both pools preserved")
