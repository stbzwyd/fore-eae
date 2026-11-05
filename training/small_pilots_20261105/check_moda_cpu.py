"""Behavioral sampling contracts on the actual frozen CF pack; no GPU."""
from pathlib import Path
import json,sys,types,pickle,numpy as np
import moda_data as m
HERE=Path(__file__).resolve().parent
CF=Path(json.loads((HERE/'MODA_FRAME_PLAN.json').read_text())['cf_demos'])
branch,other,stats=m.prepare(CF)
assert (stats['branch_segments'],len(branch),len(other))==(841,4350,78450)
rng=np.random.default_rng(42);window=set(branch.tolist())
draws=np.array([m.draw_frame(branch,other,rng) for _ in range(100000)])
fraction=sum(x in window for x in draws)/len(draws)
assert abs(fraction-1/3)<.01
np.random.seed(42);first=[m.draw_frame(branch,other,np.random) for _ in range(100)]
np.random.seed(42);assert first==[m.draw_frame(branch,other,np.random) for _ in range(100)]
# Exact access by the reference adapter must not be randomized by primary-CF
# sampling. A lightweight fake isolates this semantic contract from image I/O.
dl=types.ModuleType('openpi.training.data_loader')
class CFMock:
    def __init__(self):
        self._episode_range=None;self._segments=json.loads((CF/'segments.json').read_text());self._state=np.load(CF/'state.npy');self._frames=np.arange(len(self._state))
    def __getitem__(self,i):return int(self._frames[i])
class StepMock:
    def _frame(self,rec,frame):return self._raw._extra[frame]
dl.CfDemoDataset=CFMock;dl.StepCheckDataset=StepMock
package=types.ModuleType('openpi');training=types.ModuleType('openpi.training');training.data_loader=dl;package.training=training
sys.modules.update({'openpi':package,'openpi.training':training,'openpi.training.data_loader':dl})
craft_stub=types.ModuleType('craft_data_20261031');craft_stub.CraftDataset=StepMock
sys.modules['craft_data_20261031']=craft_stub
m.install();dataset=dl.CfDemoDataset();step=dl.StepCheckDataset();step._raw=types.SimpleNamespace(_extra=dataset)
for f in (0,200, len(dataset._state)-1):assert step._frame({'source':'cf'},f)==f
assert getattr(dataset,'_reference_frame',None) is None
assert '<locals>' not in type(dataset).__qualname__ and '<locals>' not in type(step).__qualname__
assert type(pickle.loads(pickle.dumps(step))) is type(step)
stats.update(status='PASS',empirical_100k_branch_fraction=fraction,seed42_repeated_primary_draws_identical=True,
    reference_random_access_preserved=True,all_frames_preserved=True)
(HERE/'MODA_CPU_CHECK.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats))
