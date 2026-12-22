#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=8
exec python3 -u "$(dirname "$(readlink -f "$0")")/g4_keeper.py" "$@"
