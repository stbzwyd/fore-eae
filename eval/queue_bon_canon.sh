#!/bin/bash
# In-VLA closed loop on fine-grained step instructions (E0 conditions step/arm/object/motion):
# N=8 candidates per call, selected by the check query's canonical op=score under the given instruction
# (step_eval_canon.py), against random selection among the same 8 (same sampling path, no selection).
#   round 1: s3v2 base (cf-trained policy + its check head)       e5v2_{score,random}_n8
#   round 2: B0 base (checkQ_5k = check_qlora, actions == B0)       e5q_{score,random}_canon_n8
# A100-3 (40 GB GPUs), shares the GPUs with queue_e1r1.sh (other ports). Log: logs/queue_bon_canon.log
#   setsid nohup bash queue_bon_canon.sh &
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
CKS=$RUN/checkpoints/pi05_aloha_full_base
cd $RUN/eval
export OMP_NUM_THREADS=8
log() { echo "$(date -u +%FT%TZ) $(hostname) $*" >> ../logs/queue_bon_canon.log; }
foreign() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    [ "$(ps -o user= -p $p)" != "$(whoami)" ] && echo $p
  done
}
arm() {  # name checkpoint variant select gpus port
  $JAX -u step_canon_launch.py --name $1 --checkpoint $2 --variant $3 --arm step --worker step_eval_canon.py \
    --conditions step,arm,object,motion --candidates 8 --select $4 --expert-source results/e0_b0_dev8 \
    --tasks @dev_8.txt --episodes 0-19 --gpus $5 --sims-per-gpu 2 --port-base $6 --max-retries 30 > ../logs/$1_launcher.log 2>&1
  log "$1 exit $?"
}
until [ -z "$(foreign)" ]; do sleep 300; done
log "start s3v2 score + random"
arm e5v2_score_n8 $CKS/s3B_ep0_29_5k_g8/5000 check score 0-3 61000 &
arm e5v2_random_n8 $CKS/s3B_ep0_29_5k_g8/5000 check random 4-7 61100 &
wait
until [ -z "$(foreign)" ]; do sleep 300; done
log "start B0 (checkQ) score + random"
arm e5q_score_canon_n8 $CKS/checkQ_5k/5000 check_qlora score 0-3 61000 &
arm e5q_random_canon_n8 $CKS/checkQ_5k/5000 check_qlora random 4-7 61100 &
wait
log "done"
