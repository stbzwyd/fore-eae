#!/bin/bash
# Stage A step check probe on the frozen B0 30K policy (policy actions identical to B0), once the MLP log arm frees
# GPUs 0-3. Smoke first, then 5K steps. Step captions: all 50 tasks (captions.json; the reviewed dev-8 version is captions_dev8.json).
set -e
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
PY=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
B0=/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params
cd $RUN/eval
python3 -c "import json; assert len({k.split('/')[0] for k in json.load(open('step_annotations/clean50/captions.json'))}) == 50"
while pgrep -f 'name logA_mlp_dev8' > /dev/null; do sleep 60; done
sleep 30
cd $RUN/training
COMMON="--stage A --variant check --init-params $B0 --schedule warmup_steps=200 --schedule peak_lr=3e-4 --schedule decay_steps=5000 --schedule decay_lr=3e-5"
[ -f ../logs/train_checkA_smoke.log ] || CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY -u eae_config.py --mode train $COMMON --exp-name checkA_smoke --smoke-steps 20 > ../logs/train_checkA_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $PY -u eae_config.py --mode train $COMMON --exp-name checkA_5k --steps 5000 > ../logs/train_checkA_5k.log 2>&1
