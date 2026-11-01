"""CPU fixture: same small Gemma and nonzero gates, now real 32D output."""
import os
_cpu_set = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
RECOVERY=HERE.parent/'craft_20261031/recovery_20261101'
sys.path.insert(0,str(RECOVERY))
import audit_memory as audit
if _cpu_set:
    offset=int(os.environ.get('OBJECTIVE_CPU_OFFSET','0'))
    os.sched_setaffinity(0,set(_cpu_set[offset:offset+4] or _cpu_set[:4]))
from craft_objective_model_20261101 import CraftObjectiveFixConfig,CraftObjectiveFixPi0
class Fixed(audit.TinyInit,CraftObjectiveFixPi0):pass
_native_fixture=audit.fixture

def fixture():
    def config(**kwargs):
        kwargs['action_dim']=32
        return CraftObjectiveFixConfig(**kwargs)
    audit.CraftPi0Config=config
    audit.Optimized=Fixed
    return _native_fixture()

audit.fixture=fixture
