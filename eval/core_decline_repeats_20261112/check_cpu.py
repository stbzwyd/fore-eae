import json,ast,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/core_decline_repeats_20261112'
m=json.loads((W/'MANIFEST.json').read_text());checks={}
checks['job_count']=len(m['jobs'])==24
checks['names_unique']=len({j['name'] for j in m['jobs']})==24
checks['fresh_results']=all(not Path(json.loads(Path(j['descriptor']).read_text())['out']).exists() for j in m['jobs'])
checks['contracts']=all((lambda d:d['execute']==25 and d['replicate']==j['replicate'] and d['episodes']==list(range(100)) and d['checkpoint']==j['checkpoint'])(json.loads(Path(j['descriptor']).read_text())) for j in m['jobs'])
checks['syntax']=True
for p in H.glob('*.py'):ast.parse(p.read_text())
# Frozen worker uses this exact entropy expression; repetitions must differ.
noise=[np.random.default_rng(np.random.SeedSequence([42,30400020,40,0]+([r] if r else []))).normal(size=(50,32)) for r in (0,1,2)]
checks['noise_distinct']=all(not np.array_equal(noise[i],noise[j]) for i in range(3) for j in range(i))
checks['checkpoints']=all((Path(j['checkpoint'])/'params/_METADATA').exists() for j in m['jobs'])
assert all(checks.values()),checks
(W/'CPU_CHECK.json').write_text(json.dumps(dict(status='PASS',checks=checks,manifest_sha256=hashlib.sha256((W/'MANIFEST.json').read_bytes()).hexdigest()),indent=2)+'\n');print(checks)
