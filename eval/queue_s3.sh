#!/bin/bash
# Stage 3 eval of one Stage B checkpoint on all 8 GPUs of this host, after its training process exits:
# E0 step following (paired with e0_b0_dev8 expert caches) + report, then E1 task SR (fixed exec25, dev8 x 20).
#   setsid nohup bash queue_s3.sh <exp-name> <tag> &
EXP=$1; TAG=$2
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
SIM=/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python
CK=$RUN/checkpoints/pi05_aloha_full_base/$EXP/5000
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $*" >> ../logs/queue_s3_$TAG.log; }

log "waiting for $EXP"
while pgrep -f "exp-name $EXP " > /dev/null; do sleep 60; done
[ -d $CK/params ] || { log "no checkpoint $CK"; exit 1; }
log "E0 start"
$JAX -u eae_launch.py --name e0_${TAG}_dev8 --checkpoint $CK --variant check --arm step --execute 25 \
  --tasks @dev_8.txt --episodes 0-19 --gpus 0-7 --sims-per-gpu 2 --expert-source results/e0_b0_dev8 --max-retries 30 \
  > ../logs/e0_${TAG}_dev8_launcher.log 2>&1
log "E0 exit $?"
$SIM step_e0_report.py --name e0_${TAG}_dev8 --json results/e0_${TAG}_dev8/report.json > results/e0_${TAG}_dev8/report.txt 2>&1
log "E0 report exit $?"
$JAX -u eae_launch.py --name e1_${TAG}_exec25_dev8 --checkpoint $CK --variant check --arm fixed --execute 25 \
  --tasks @dev_8.txt --episodes 0-19 --gpus 0-7 --sims-per-gpu 2 > ../logs/e1_${TAG}_exec25_dev8_launcher.log 2>&1
log "E1 exit $?"
