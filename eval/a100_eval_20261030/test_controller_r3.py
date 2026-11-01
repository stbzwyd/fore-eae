import importlib.util,json,copy
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('c',P/'controller_r3.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
expected=str(P/'runner_r2.py');v=dict(pid=12,ticks=34,uid=1007,argv=['setsid','nohup','/usr/bin/python3','-B','-u',expected],state='R',script=expected)
original_ident=c.ident
cases=[]
for name,w,want in [
 ('exec_wrapper',dict(v),True),
 ('exec_python',dict(v,argv=['/usr/bin/python3','-B','-u',expected]),True),
 ('pid_reused',dict(v,ticks=35),False),
 ('foreign_uid',dict(v,uid=1008),False),
 ('different_script',dict(v,argv=['python','unrelated.py']),False),
 ('zombie',dict(v,state='Z'),False),
 ('missing',None,False)]:
 c.ident=lambda pid,w=w:w;actual=c.same(v);assert actual==want,(name,actual);cases.append(dict(test=name,passed=True))
c.ident=original_ident
state=c.read(P/'runtime/state.json');manifest=c.read(P/'manifest.frozen.json');formal=[j for j in manifest['jobs'] if not j.get('smoke')]
records=[];c.collect=lambda *args:None;c.atomic=lambda path,value:records.append(dict(path=str(path),value=value));c.reconcile_attempts(state,formal)
for case,score in [('fm43_original',112),('press43_original',95),('fm43_screen2',109)]:
 n='a100r2_20261030_e1_'+case;assert state['jobs'][n]['attempt']==0;assert state['jobs'][n]['status']=='COMPLETE';assert state['jobs'][n]['summary']['successes']==score
cases.append(dict(test='earliest_attempt_not_highest_or_latest_score',passed=True))
for case in ('a100r2_20261030_e1_press43_screen2','a100r2_20261030_e0_fm42_r0'):
 assert state['jobs'][case]['attempt']==0 and state['jobs'][case]['status']=='RUNNING'
 assert c.same(state['jobs'][case]['runner'])
cases.append(dict(test='real_active_primary_adopted',passed=True))
output=P.parents[1]/'validation/status_20261031/update_0917/runtime_audit/CPU_ACCEPTANCE_R3.json';output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(dict(status='PASS',cases=cases,reconciliation_preview=records),indent=2)+'\n')
print(json.dumps(dict(status='PASS',tests=len(cases),output=str(output))))
