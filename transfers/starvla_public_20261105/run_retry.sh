#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "$0")" || exit 1
exec 9>supervisor.lock
flock -n 9 || exit 0
for attempt in 1 2 3; do
  if [ -f CANCELLED_BY_USER.json ] || [ -f H20_CANCELLED_BY_USER.json ]; then
    printf '%s\n' 'CANCELLED_BY_USER: extra model downloads are retired.'
    exit 0
  fi
  python3 download_parallel.py && exit 0
  [ "$attempt" -eq 3 ] && exit 1
  sleep 20
done
