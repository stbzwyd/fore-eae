#!/bin/bash
# User 2026-10-21: on GPUs 0-3, once E1 bon4 score + random finish, run the held-out step check evaluation and Plan A
# (check-only LoRA, variant check_qlora) before E1 bon8 random (taken over from queue_e1_fix.sh):
#   held-out data (ck_heldout_data.py: e0 + train control, started separately) complete
#   bon4 score + random done -> held-out eval of checkA_5k (freeze bug: SigLIP MLP trained) and checkA_fix_5k (GPUs 0, 1),
#                               tests/t_check_qlora.py (GPU 2; its 16:05Z run on GPU 4 filled the GPU and was killed)
#                            -> after bon4 medoid exits: resume it if incomplete (2026-10-21 16:26Z: the t_check_qlora run
#                               on GPU 4 ran its sims out of memory; shard 1 used its retries and failed). 20 shards on
#                               GPUs 0-3 spread the failed shard's scenes over 5 workers
#                            -> train checkQ_5k (GPUs 0-3, same recipe as checkA_fix_5k) if t_check_qlora all passed
#                            -> t_bon_equiv.py (W/P1-P3) + held-out eval of checkQ_5k (GPU 0)
#                            -> E1 bon8 random on checkA_fix_5k (GPUs 0-3; selection is random, so the checker is moot)
set -u
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
B0=/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params
CKS=$RUN/checkpoints/pi05_aloha_full_base
HO=results/ck_heldout
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $*" >> ../logs/queue_planA.log; }
running() { pgrep -f "eae_launch.py --name $1 " > /dev/null; }
heldout() {  # name checkpoint variant gpu: both data sources
  for src in e0 train; do
    CUDA_VISIBLE_DEVICES=$4 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda $JAX -u ck_heldout_eval.py --data $HO/$src \
      --checkpoint $2 --variant $3 --out $HO/eval_$1_$src.json > ../logs/ck_heldout_$1_$src.log 2>&1
    log "held-out $1 $src exit $?"
  done
}

while running e1fix_bon4_score_dev8 || running e1fix_bon4_random_dev8; do sleep 60; done
log "GPUs 0-3 free"
while [ ! -f $HO/e0/complete.json ] || [ ! -f $HO/train/complete.json ]; do sleep 60; done
log "held-out data complete; evaluating checkA_5k, checkA_fix_5k"
heldout checkA_5k $CKS/checkA_5k/5000 check 0 &
heldout checkA_fix_5k $CKS/checkA_fix_5k/5000 check 1 &
(cd ../tests && CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda $JAX -u t_check_qlora.py > ../logs/t_check_qlora.log 2>&1
 log "t_check_qlora exit $?") &
wait

while running e1fix_bon4_medoid_dev8; do sleep 60; done
if ! python3 -c "import json,sys; sys.exit(not json.load(open('results/e1fix_bon4_medoid_dev8/summary.json'))['complete'])"; then
  log "resuming e1fix_bon4_medoid_dev8 (GPUs 0-3, 5 sims per GPU)"
  $JAX -u eae_launch.py --name e1fix_bon4_medoid_dev8 --checkpoint $CKS/checkA_fix_5k/5000 --variant check --arm bon --candidates 4 \
    --select medoid --execute 25 --tasks @dev_8.txt --episodes 0-19 --gpus 0-3 --sims-per-gpu 5 --port-base 59600 \
    > ../logs/e1fix_bon4_medoid_dev8_resume_launcher.log 2>&1
  log "medoid resume exit $?"
fi

if ! $JAX -c "import json,sys; r=json.load(open('../tests/t_check_qlora_results.json')); sys.exit(len(r) < 12 or not all(v['passed'] for v in r.values()))"; then
  log "t_check_qlora not all passed: no checkQ_5k training"
else
log "training checkQ_5k (check_qlora)"
cd $RUN/training
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $JAX -u eae_config.py --mode train --stage A --variant check_qlora \
  --exp-name checkQ_5k --steps 5000 --init-params $B0 --schedule warmup_steps=200 --schedule peak_lr=3e-4 \
  --schedule decay_steps=5000 --schedule decay_lr=3e-5 > ../logs/train_checkQ_5k.log 2>&1
log "training exit $?"
cd $RUN/eval
CK=$CKS/checkQ_5k/5000
if [ -d $CK/params ]; then
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda $JAX -u ../tests/t_bon_equiv.py $CK check_qlora > ../logs/t_bon_equiv_checkQ.log 2>&1
  log "t_bon_equiv checkQ_5k exit $? (tests/t_bon_equiv_results_checkQ_5k.json)"
  heldout checkQ_5k $CK check_qlora 0
else
  log "no $CK"
fi
fi

log "E1 bon8 random (GPUs 0-3)"
$JAX -u eae_launch.py --name e1fix_bon8_random_dev8 --checkpoint $CKS/checkA_fix_5k/5000 --variant check --arm bon --candidates 8 \
  --select random --execute 25 --tasks @dev_8.txt --episodes 0-19 --gpus 0-3 --sims-per-gpu 2 --port-base 59600 \
  > ../logs/e1fix_bon8_random_dev8_launcher.log 2>&1
log "bon8 random exit $?"
