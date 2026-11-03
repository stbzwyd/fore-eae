#!/usr/bin/python3
"""Route new control calls separately from in-flight checkpoint transports."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent

def selected_config(argv):
    if argv and argv[0] == "--ssh":
        return HERE / "config.previous.json"
    purpose = "manual"
    for index, arg in enumerate(argv):
        if arg == "--purpose" and index + 1 < len(argv):
            purpose = argv[index + 1]
        elif arg.startswith("--purpose="):
            purpose = arg.split("=", 1)[1]
    if purpose in ("weight_source", "weight_destination"):
        return HERE / "config.previous.json"
    return HERE / "config.credit.json"

if "FORE_PIPE_CONFIG" not in os.environ:
    os.environ["FORE_PIPE_CONFIG"] = str(selected_config(sys.argv[1:]))
sys.path.insert(0, str(LEGACY))
from client import main
raise SystemExit(main())
