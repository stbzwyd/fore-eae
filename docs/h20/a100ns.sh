#!/bin/bash
# Run a command on H20 with the A100 directory layout: /data/yandong.wang/workspace is bind-mounted (private mount
# namespace, fake root via a user namespace) from the local mirror ~/a100root/data/yandong.wang/workspace.
# Files written inside belong to yandong.wang outside. GPUs / network work as usual.
#   ~/a100ns.sh <command> [args...]      e.g. ~/a100ns.sh bash -c 'cd /data/yandong.wang/workspace/fore && ls'
exec unshare -rm bash -c 'mount --bind "$HOME/a100root/data/yandong.wang/workspace" /data/yandong.wang/workspace && exec "$@"' a100ns "$@"
