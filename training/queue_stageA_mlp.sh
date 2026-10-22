#!/bin/bash
# after the Stage A log arm frees GPUs 0,2,3,4: Stage A with the MLP head, then its action-agnostic control
cd /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training
while pgrep -f 'name logA_eae_dev8' > /dev/null; do sleep 60; done
sleep 30
for spec in "eae_mlp eaeA_mlp_5k" "agnostic_mlp agnA_mlp_5k"; do
  set -- $spec
  CUDA_VISIBLE_DEVICES=0,2,3,4 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 /data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python -u eae_config.py --mode train --stage A --variant $1 --exp-name $2 --steps 5000 --init-params /data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params --schedule warmup_steps=200 --schedule peak_lr=3e-4 --schedule decay_steps=5000 --schedule decay_lr=3e-5 > ../logs/train_$2.log 2>&1
done
