#!/bin/bash
# Native H20-1/2 execution: all runtime and outputs physically reside on NFS.
set -euo pipefail
umask 000
node_key=${1:?usage: shared_namespace.sh h20-1-or-h20-2 command args...}
shift
case "$node_key" in
  h20-1) expected_host=dsw-256308- ;;
  h20-2) expected_host=dsw-256309- ;;
  *) echo "Unsupported node: $node_key" >&2; exit 2 ;;
esac
case "$(hostname)" in "$expected_host"*) ;; *) echo "Wrong host for $node_key" >&2; exit 2 ;; esac
workspace_root=/data/yandong.wang/workspace
shared_root=$workspace_root/fore/h20_shared_20261104
node_root=$shared_root/validation/gpu_pool_20261104/nodes/$node_key
export FORE_POOL_SOURCE_E=$workspace_root/fore/v2/runs/20261020_eae
export FORE_POOL_SHARED_ROOT=$shared_root
export FORE_POOL_SIM_PYTHON=$workspace_root/fore/benchmarks/envs/robotwin-sim/bin/python
export FORE_POOL_LEGACY_E=
export FORE_POOL_LOG_ROOT=$node_root/logs/official
mkdir -p "$FORE_POOL_LOG_ROOT"
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export PYTHONDONTWRITEBYTECODE=1
for directory in tmp numba matplotlib cuda torch xdg; do mkdir -p "$node_root/cache/$directory"; done
export TMPDIR=$node_root/cache/tmp
export NUMBA_CACHE_DIR=$node_root/cache/numba
export MPLCONFIGDIR=$node_root/cache/matplotlib
export CUDA_CACHE_PATH=$node_root/cache/cuda
export TORCH_EXTENSIONS_DIR=$node_root/cache/torch
export XDG_CACHE_HOME=$node_root/cache/xdg
exec "$@"
