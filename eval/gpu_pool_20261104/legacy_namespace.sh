#!/bin/bash
# Preserve old read-only environment/checkpoint paths while new outputs remain
# physically on canonical NFS /data/yandong.wang, not the local mirror.
set -euo pipefail
node_key=${1:?host-key required}
shift
case "$node_key:$(hostname)" in
  h20-3:dsw-256310-*|h20-4:dsw-256313-*) ;;
  *) echo 'legacy namespace: wrong host-key' >&2; exit 2 ;;
esac
shared_root=/data/yandong.wang/workspace/fore/h20_shared_20261104
old_workspace="$HOME/a100root/data/yandong.wang/workspace"
test -d "$shared_root" && test ! -L "$shared_root"
test -d "$old_workspace"
# Open before hiding the physical workspace. The inherited FD keeps a direct
# reference to the true NFS directory across the namespace bind.
exec {shared_fd}<"$shared_root"
exec unshare -rm bash -c '
  set -euo pipefail
  source_fd=$1; shared_root=$2; old_workspace=$3; shift 3
  mount --make-rprivate /
  # Preserve a reachable mount before hiding its original parent. Binding a
  # now-hidden NFS directory through an fd is rejected by this user namespace.
  staging=$(mktemp -d /tmp/fore-pool-shared.XXXXXX)
  trap '\''umount "$staging" 2>/dev/null || true; rmdir "$staging" 2>/dev/null || true'\'' EXIT
  mount --bind "/proc/self/fd/$source_fd" "$staging"
  mount --bind "$old_workspace" /data/yandong.wang/workspace
  test ! -L "$shared_root"
  mkdir -p "$shared_root"
  mount --bind "$staging" "$shared_root"
  umount "$staging"
  rmdir "$staging"
  trap - EXIT
  exec {source_fd}<&-
  export FORE_POOL_SHARED_ROOT="$shared_root"
  export FORE_POOL_SOURCE_E=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
  exec "$@"
' fore-legacy-physical "$shared_fd" "$shared_root" "$old_workspace" "$@"
