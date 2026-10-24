"""Run sim_smoke.py with the same environment as an E sim worker (eae_launch.sim_environment).
Usage: $SIM run_smoke.py <gpu> <task> <episode> <out.npz> [vk_icd]"""
import subprocess, sys
sys.path.insert(0, '/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval')
import eae_launch
gpu, rest = sys.argv[1], sys.argv[2:5]
env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
if len(sys.argv) > 5: env['VK_ICD_FILENAMES'] = sys.argv[5]
script = '/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/scratch/sim_smoke.py'
sys.exit(subprocess.run([str(eae_launch.SIM), '-u', script, *rest], env=env).returncode)
