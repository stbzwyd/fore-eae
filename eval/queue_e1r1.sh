#!/bin/bash
# E1 noise replicate 1 (same official scenes, different sampling noise; --replicate 1), A100-3, after the control queue
# (queue_s3.sh s3ctrl) logs "E1 exit". B0 + s3v2 in parallel (4 GPUs each), then s3ctrl + s3v1.
# Replicate 0 is the existing e1_*_exec25_dev8 runs; pooled = 320 episodes per arm.
# Refuses to start a pair while another user's process holds GPU memory (A100-2 was taken by an 8-GPU training on
# 2026-10-23 02:54Z; the first attempt there was stopped and moved to results/_aborted_e1r1_*).
#   setsid nohup bash queue_e1r1.sh &
RUN=/data/yandong.wang/workspace/fore/v2/runs/20261020_eae
JAX=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
B0=/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000
CKS=$RUN/checkpoints/pi05_aloha_full_base
cd $RUN/eval
log() { echo "$(date -u +%FT%TZ) $(hostname) $*" >> ../logs/queue_e1r1.log; }
foreign() {  # GPU compute processes not owned by me
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    [ "$(ps -o user= -p $p)" != "$(whoami)" ] && echo $p
  done
}
wait_free() {  # no foreign GPU process, no other eval launcher of mine (eae_launch / g2_launch)
  until [ -z "$(foreign)" ] && ! pgrep -f 'eae_launch.py|g2_launch.py' > /dev/null; do sleep 300; done
}
e1() {  # name checkpoint variant gpus
  $JAX -u eae_launch.py --name $1 --checkpoint $2 --variant $3 --arm fixed --execute 25 --replicate 1 \
    --tasks @dev_8.txt --episodes 0-19 --gpus $4 --sims-per-gpu 2 --max-retries 30 > ../logs/$1_launcher.log 2>&1
  log "$1 exit $?"
}

log "waiting for control E1"
until dd if=../logs/queue_s3_s3ctrl.log iflag=direct bs=1M 2>/dev/null | grep -aq 'E1 exit\|no checkpoint'; do sleep 120; done
wait_free
log "start B0 + s3v2"
e1 e1r1_b0_exec25_dev8 $B0 base 0-3 &
e1 e1r1_s3v2_exec25_dev8 $CKS/s3B_ep0_29_5k_g8/5000 check 4-7 &
wait
[ -d $CKS/s3B_ctrl_5k_g8/5000/params ] || { log "no control checkpoint"; exit 1; }
wait_free
log "start s3ctrl + s3v1"
e1 e1r1_s3ctrl_exec25_dev8 $CKS/s3B_ctrl_5k_g8/5000 check 0-3 &
e1 e1r1_s3v1_exec25_dev8 $CKS/s3B_ep0_9_5k_g8/5000 check 4-7 &
wait
log "done"
