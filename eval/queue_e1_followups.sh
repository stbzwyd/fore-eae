#!/bin/bash
# Follow-ups of the runs started 2026-10-21 ~10:50 UTC, each as soon as its GPUs or inputs are free:
#   logA_agnmlp_dev8 done -> its calibration (E2 baseline, as logA_mlp_dev8)
#   E1 bon4 score + random done (GPUs 0-3) -> E1 bon4 medoid and bon8 score
#   E0 e0_b0_dev8 done (GPUs 4-7) -> E0 report, then E1 bon8 random on GPUs 4-7
set -u
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
SIM=/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python
CK=$RUN/checkpoints/pi05_aloha_full_base/checkA_5k/5000
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $*" >> ../logs/queue_e1_followups.log; }
running() { pgrep -f "eae_launch.py --name $1 " > /dev/null; }
bon() {  # name candidates select gpus port_base
  $JAX -u eae_launch.py --name $1 --checkpoint $CK --variant check --arm bon --candidates $2 --select $3 --execute 25 \
    --tasks @dev_8.txt --episodes 0-19 --gpus $4 --sims-per-gpu 2 --port-base $5 > ../logs/$1_launcher.log 2>&1
}

(  # E2 baseline calibration
  while running logA_agnmlp_dev8; do sleep 60; done
  log "logA_agnmlp_dev8 finished; calibrating"
  $JAX eae_calibrate.py --results results/logA_agnmlp_dev8 --quantile 0.9 --out results/logA_agnmlp_dev8/thresholds_q90.json \
    > results/logA_agnmlp_dev8/calibrate_report.txt 2>&1
  log "calibration exit $?"
) &

(  # GPUs 0-3: E1 follow-ups
  while running e1_bon4_score_dev8 || running e1_bon4_random_dev8; do sleep 60; done
  log "E1 bon4 score/random finished; launching bon4 medoid + bon8 score on GPUs 0-3"
  bon e1_bon4_medoid_dev8 4 medoid 0-3 59600 &
  bon e1_bon8_score_dev8 8 score 0-3 59700 &
  wait; log "E1 bon4 medoid + bon8 score finished"
) &

(  # GPUs 4-7: E0 report, then bon8 random
  while running e0_b0_dev8; do sleep 60; done
  log "E0 finished; report"
  $SIM step_e0_report.py --name e0_b0_dev8 --json results/e0_b0_dev8/report.json > results/e0_b0_dev8/report.txt 2>&1
  log "E0 report exit $?; launching bon8 random on GPUs 4-7"
  while running logA_agnmlp_dev8; do sleep 60; done  # shares GPU 7
  bon e1_bon8_random_dev8 8 random 4-7 59800
  log "E1 bon8 random finished"
) &

wait
log "queue done"
