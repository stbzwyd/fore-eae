"""T7b: EaeAdapter actions == official Adapter (policy.infer) actions, same process/GPU, official first inputs."""
import sys
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RUN/'eval'), str(RUN/'training')]
import eae_config
eae_config.prepare_imports()
OFF = Path('/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50')
sys.path.insert(0, str(OFF))
from official_adapter import Adapter
import eae_serve
from openpi.policies import policy_config
ckpt = eae_config.CONTROL/'checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000'
_, cfg = eae_config.build_config(variant='base', exp_name='serve')
policy = policy_config.create_trained_policy(cfg, ckpt, sample_kwargs={'num_steps': 10})
ours, theirs = eae_serve.EaeAdapter(policy, None, False), Adapter(policy)
for ep in ('episode000', 'episode001'):
    f = np.load(OFF/'official_episodes/adjust_bottle'/ep/'first_inputs.npz')
    images = [f[f'image_{i}'] for i in range(3)]
    lang = __import__('json').loads((OFF/'official_episodes/adjust_bottle'/ep/'result.json').read_text())['language']
    a = ours.predict_action(images, f['policy_state'], lang, noise=f['noise'])['actions']
    b = theirs.predict_action(images, f['policy_state'], lang, noise=f['noise'])['actions']
    c = theirs.predict_action(images, f['policy_state'], lang, noise=f['noise'])['actions']
    print(ep, 'ours-vs-official max diff', float(np.abs(a-b).max()), '| official repeat diff', float(np.abs(b-c).max()), a.dtype, b.dtype)
