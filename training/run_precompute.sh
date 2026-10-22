#!/bin/bash
# Launch 8 feature-precompute shards (one per GPU) in the background.
cd "$(dirname "$0")"
PY=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
mkdir -p ../logs
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
    nohup $PY -u precompute_fs.py --shard $g --num-shards 8 > ../logs/precompute_shard$g.log 2>&1 &
done
