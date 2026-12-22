#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=8
exec python3 "$(dirname "$(readlink -f "$0")")/pool_status.py" "$@"
