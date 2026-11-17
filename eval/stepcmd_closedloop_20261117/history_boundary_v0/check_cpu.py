from closed_common import *
import sys,types,py_compile
checks=[]
for path in H.glob('*.py'):py_compile.compile(str(path),doraise=True)
checks.append('all Python sources compile')
# Test state machine independently of simulator imports.
sys.modules['step_eval']=types.SimpleNamespace(step_captions=types.SimpleNamespace(SCENERY=set()),snapshot=lambda env,objects:({}, {'obj':[env['t'],0,0]}),step_success=lambda env,expert,frames,before,objects,final:env.get('complete',False))
from step_monitor import Monitor
steps=[dict(caption=str(i),frames=[]) for i in range(3)];env=dict(t=0,complete=False)
m=Monitor(env,{'obj':{}},[{}, {}, {}],steps);m.advance(env,50);assert m.k==0 and m.caption()=='0'
env.update(t=1,complete=True);m.advance(env,100);assert m.k==1 and m.caption()=='1' and m.before['obj'][0]==1
m.advance(env,150);assert m.k==2;m.advance(env,200);assert m.k==3;m.advance(env,250);assert m.k==3 and len(m.events)==3
checks.append('single-step monotone advancement and live-state before snapshot')
assert (H/'serve.py').read_bytes()==(E/'eval/bigdiff_rep1_20261116/serve.py').read_bytes()
checks.append('policy server source byte-identical to previously used native server')
p=panel();assert len(p['models'])*len(p['tasks'])*len(p['conditions'])*len(p['scenes'][TASKS[0]])==1500
checks.append('three models five tasks two conditions fifty original scenes')
atomic(W/'CPU_CHECK.json',dict(utc=now(),status='PASS',checks=checks,does_not_replace_simulator_gate=True))
print('PASS',len(checks))
