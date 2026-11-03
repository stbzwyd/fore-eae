#!/usr/bin/python3
"""Control/weight routing for the explicit post-bridge-return generation."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def config_for(argv):
    if argv and argv[0] == '--ssh':
        return HERE / 'config.weight.json'
    purpose = 'manual'
    for index, arg in enumerate(argv):
        if arg == '--purpose' and index + 1 < len(argv):
            purpose = argv[index + 1]
        elif arg.startswith('--purpose='):
            purpose = arg.split('=', 1)[1]
    lane = 'weight' if purpose in ('weight_source', 'weight_destination') else 'control'
    return HERE / f'config.{lane}.json'


if 'FORE_PIPE_CONFIG' not in os.environ:
    os.environ['FORE_PIPE_CONFIG'] = str(config_for(sys.argv[1:]))
sys.path.insert(0, str(HERE.parent))
from client import main
raise SystemExit(main())
