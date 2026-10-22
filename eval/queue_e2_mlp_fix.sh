#!/bin/bash
# E2 baseline redo on a frozen B0 (eaeA_mlp_5k had SigLIP MlpBlock_0 trained, freeze regex bug), user 2026-10-21:
# only the MLP log arm. On GPUs 4-7 once E1 bon4 medoid + bon8 score free them (queue_e1_fix.sh):
#   train eaeA_mlp_fix_5k -> t_bon_equiv.py (W/P1-P3) -> log arm logA_mlp_fix_dev8 -> calibration (q90, as logA_mlp_dev8)
set -u
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
B0=/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params
CK=$RUN/checkpoints/pi05_aloha_full_base/eaeA_mlp_fix_5k/5000
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $*" >> ../logs/queue_e2_mlp_fix.log; }
running() { pgrep -f "eae_launch.py --name $1 " > /dev/null; }

while running e1fix_bon4_medoid_dev8 || running e1fix_bon8_score_dev8; do sleep 60; done
log "GPUs 4-7 free; training eaeA_mlp_fix_5k"
cd $RUN/training
CUDA_VISIBLE_DEVICES=4,5,6,7 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $JAX -u eae_config.py --mode train --stage A --variant eae_mlp \
  --exp-name eaeA_mlp_fix_5k --steps 5000 --init-params $B0 --schedule warmup_steps=200 --schedule peak_lr=3e-4 \
  --schedule decay_steps=5000 --schedule decay_lr=3e-5 > ../logs/train_eaeA_mlp_fix_5k.log 2>&1
log "training exit $?"
cd $RUN/eval
[ -d $CK/params ] || { log "no $CK; stop"; exit 1; }
CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda $JAX -u ../tests/t_bon_equiv.py $CK eae_mlp > ../logs/t_bon_equiv_eaeA_mlp_fix.log 2>&1
python3 -c "import json,sys; r=json.load(open('../tests/t_bon_equiv_results_eaeA_mlp_fix_5k.json')); sys.exit(not all(v['passed'] for v in r.values()))" \
  || { log "equivalence FAILED (tests/t_bon_equiv_results_eaeA_mlp_fix_5k.json); no log arm"; exit 1; }
log "equivalence passed; log arm logA_mlp_fix_dev8"
$JAX -u eae_launch.py --name logA_mlp_fix_dev8 --checkpoint $CK --variant eae_mlp --arm log --tasks @dev_8.txt --episodes 0-19 \
  --gpus 4-7 --sims-per-gpu 2 --port-base 59400 > ../logs/logA_mlp_fix_dev8_launcher.log 2>&1
log "log arm exit $?; calibrating"
$JAX eae_calibrate.py --results results/logA_mlp_fix_dev8 --quantile 0.9 --out results/logA_mlp_fix_dev8/thresholds_q90.json \
  > results/logA_mlp_fix_dev8/calibrate_report.txt 2>&1
log "calibration exit $?"
