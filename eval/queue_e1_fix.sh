#!/bin/bash
# Replaces queue_e1_followups.sh (stopped 2026-10-21 ~12:40 UTC: checkA_5k is not a frozen B0, see tests/t_bon_equiv.py).
#   E0 e0_b0_dev8 done                        -> E0 report
#   checkA_fix_5k trained                     -> t_bon_equiv.py on it; E1 only if W/P1-P3 pass
#   equivalence passed and E0 done (GPUs 4-7) -> E1 bon4 score + random (GPUs 0-3), bon4 medoid + bon8 score (GPUs 4-7)
#   bon4 score + random done                  -> E1 bon8 random (GPUs 0-3)
set -u
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
SIM=/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python
CK=$RUN/checkpoints/pi05_aloha_full_base/checkA_fix_5k/5000
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $*" >> ../logs/queue_e1_fix.log; }
running() { pgrep -f "eae_launch.py --name $1 " > /dev/null; }
bon() {  # name candidates select gpus port_base
  $JAX -u eae_launch.py --name $1 --checkpoint $CK --variant check --arm bon --candidates $2 --select $3 --execute 25 \
    --tasks @dev_8.txt --episodes 0-19 --gpus $4 --sims-per-gpu 2 --port-base $5 > ../logs/$1_launcher.log 2>&1
}

(  # E0 report
  while running e0_b0_dev8; do sleep 60; done
  log "E0 finished; report"
  $SIM step_e0_report.py --name e0_b0_dev8 --json results/e0_b0_dev8/report.json > results/e0_b0_dev8/report.txt 2>&1
  log "E0 report exit $?"
) &

(  # E1 on the fixed Stage A checkpoint
  while pgrep -f "exp-name checkA_fix_5k" > /dev/null; do sleep 60; done
  [ -d $CK/params ] || { log "checkA_fix_5k ended without $CK; no E1"; exit 1; }
  log "checkA_fix_5k trained; equivalence test"
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda $JAX -u ../tests/t_bon_equiv.py $CK > ../logs/t_bon_equiv_checkA_fix.log 2>&1
  python3 -c "import json,sys; r=json.load(open('../tests/t_bon_equiv_results_checkA_fix_5k.json')); sys.exit(not all(v['passed'] for v in r.values()))" \
    || { log "equivalence FAILED (tests/t_bon_equiv_results_checkA_fix_5k.json); no E1"; exit 1; }
  log "equivalence passed"
  while running e0_b0_dev8; do sleep 60; done
  log "launching E1 bon4 score/random (GPUs 0-3), bon4 medoid/bon8 score (GPUs 4-7)"
  bon e1fix_bon4_medoid_dev8 4 medoid 4-7 59800 &
  bon e1fix_bon8_score_dev8 8 score 4-7 59900 &
  ( bon e1fix_bon4_score_dev8 4 score 0-3 59600 & bon e1fix_bon4_random_dev8 4 random 0-3 59700 & wait
    log "E1 bon4 score/random finished; launching bon8 random on GPUs 0-3"
    bon e1fix_bon8_random_dev8 8 random 0-3 59600 ) &
  wait; log "E1 arms finished"
) &

wait
log "queue done"
