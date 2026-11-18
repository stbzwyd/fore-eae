from reorder_common import *
import py_compile,ast
for f in H.glob('*.py'):py_compile.compile(str(f),doraise=True)
from semantics import block_goal
p={'block1':[0,0,.75],'block2':[0,0,.80],'block3':[0,0,.85]}
assert block_goal(p,['block1','block2','block3'],True,True)
assert not block_goal(p,['block3','block2','block1'],True,True)
p={'block1':[.08,0,.75],'block2':[0,0,.75],'block3':[-.08,0,.75]}
assert block_goal(p,['block3','block2','block1'],False,True)
assert not block_goal(p,['block1','block2','block3'],False,True)
assert not block_goal(p,['block3','block2','block1'],False,False)
source=(H/'common50.py').read_text();available={n.name for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
assert {'contract','source_check','identity','selections','episode_dir','existing'}<=available
assert (H/'serve.py').read_bytes()==(E/'eval/bigdiff_rep1_20261116/serve.py').read_bytes()
atomic(W/'CPU_CHECK.json',dict(utc=now(),status='PASS',checks=['compile','reversed stack/row predicates discriminate default','open grippers required','native worker adapter API','same policy server source'],simulator_smoke_pending=True))
print('PASS')
