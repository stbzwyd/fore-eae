#!/bin/bash
# rebuild patched curobo, then MotionGen test without/with CUDA graph (each capped at 10 min). Log: ~/logs/curobo_round.log
~/a100ns.sh bash ~/h20_build_curobo.sh 2>&1 | grep -v cuobjdump | tail -8
for g in 0 1; do
  ~/a100ns.sh bash -c "cd /tmp; CUDA_VISIBLE_DEVICES=1 timeout 600 /data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python /data/yandong.wang/workspace/fore/v2/runs/20261020_eae/scratch/curobo_test2.py $g 2>&1 | grep -v 'Warp CUDA' | tail -2; echo exit=\${PIPESTATUS[0]}"
done
echo ROUND_DONE
