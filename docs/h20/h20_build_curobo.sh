#!/bin/bash
# Rebuild cuRobo's CUDA extensions for sm_80 + sm_90 on the H20 copy (run inside ~/a100ns.sh).
# The A100 build only has sm_80 kernels ("no kernel image is available" on H20). Originals are kept in _sm80_from_a100/.
set -e
W=/data/yandong.wang/workspace
C=$W/fore/benchmarks/RoboTwin2/envs/curobo
L=$C/src/curobo/curobolib
if [ ! -d $L/_sm80_from_a100 ]; then mkdir $L/_sm80_from_a100; mv $L/*.so $L/_sm80_from_a100/; fi
export CUDA_HOME=$W/shared/envs/cuda-12.4 PATH=$W/shared/envs/cuda-12.4/bin:$W/fore/benchmarks/envs/robotwin-sim/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.0;9.0" MAX_JOBS=32 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.7.8
cd $C
nvcc --version | tail -1
python setup.py build_ext --inplace --force 2>&1 | tail -5
ls -la $L/*.so
python -c "import torch, curobo.curobolib.kinematics_fused_cu as k; print('import ok', k.__file__)"
