"""CPU contracts; all mutable paths redirected into a temporary project fixture."""
import copy,fcntl,json,os,subprocess,sys,tempfile,time,types
from pathlib import Path
import followup_core as c
import followup_coordinator_r3 as co
checks={}
def check(name,condition):
 if not condition:raise AssertionError(name)
 checks[name]='PASS'
def row(alpha,arm,press,whole,push=0):return dict(alpha=alpha,arm_count=arm,press_count=press,whole_delta=whole,push_delta=push,case=str(alpha))
check('I1_gate_and_alpha_tie',c.select('I1',[row(.3,95,0,-.05),row(.5,95,0,-.04),row(.7,105,0,-.051)])['selected']['alpha']==.3)
check('I2_push_constraint',c.select('I2',[row(.3,0,8,-.01,-.051),row(.5,0,6,-.05,-.05),row(.7,0,6,0,0)])['selected']['alpha']==.5)
check('no_eligible_is_not_success',c.select('I1',[row(.3,100,0,-.1)])['status']=='NO_ELIGIBLE_ALPHA')
paired={}
for tag in ['030','050','070']:
 case='i1a'+tag;base='fm42';bn='base_e0';mn=case+'_e0'
 def cell(n,b,m):return dict(status='COMPLETE',n=n,successes={bn:b,mn:m})
 ident=lambda c,n:dict(case=c,name=n,batch_id=cmod.BATCH,machine='a100-3')
 cmod=c
 paired[(case,'e0')]=dict(baseline=ident(base,bn),method=ident(case,mn),result=dict(panels={'arm':cell(106,82,95),'grasp_push':cell(180,50,60)},motion_by_pair={'press->raise':cell(18,0,5)}))
 paired[(case,'e1')]=dict(baseline=ident(base,'base_e1'),method=ident(case,case+'_e1'),result=dict(status='COMPLETE',n=160,successes={base:112,case:111},delta_vs_first={base:0,case:-1/160}))
rows=co.paired_rows('I1',paired)
check('selection_uses_paired_counts_actual_n',rows[0]['arm_delta']==13/106 and rows[0]['whole_delta']==-1/160)
paired[('i1a070','e0')]['result']['panels']['arm']['n']=105
try:co.paired_rows('I1',paired);bad=False
except ValueError:bad=True
check('different_alpha_eligible_n_is_technical',bad)
with tempfile.TemporaryDirectory(dir=c.E/'validation/four_tweaks_20261031') as d:
 root=Path(d);q=root/'q';q.mkdir();r=root/'r';r.mkdir();c.Q=q;c.R=r;co.Q=q;co.R=r
 c.once(q/'v0.json',dict(jobs=[]));c.atomic(q/'QUEUE_REVISION_CURRENT.json',dict(registry=str(q/'v0.json'),sha256=c.sha(q/'v0.json')))
 j=dict(name='test',case='x',kind='e0',panel='original',replicate=1,batch_id='batch',checkpoint='/never',queue_disabled=True,continuation_hold='HOLD_UNTIL_CD_TRAIN_TERMINAL')
 a=c.append_jobs([j],'fixture',r/'admit.json');old=c.sha(q/'v0.json');b=c.append_jobs([j],'fixtureagain',r/'admit2.json')
 check('revision_atomic_hash_dedup',len(c.registry()['jobs'])==1 and old==c.sha(q/'v0.json') and b['status']=='ALREADY_ADMITTED')
 try:c.append_jobs([dict(j,checkpoint='/changed')],'bad',r/'bad.json');bad=False
 except ValueError:bad=True
 check('conflicting_identity_rejected',bad)
 c.release_phase2();check('phase2_hold_released_in_new_revision',not c.registry()['jobs'][0]['queue_disabled'] and old==c.sha(q/'v0.json'))
 # Even inherited GPU locks cannot bypass an orphan native GPU process.
 original_query=co.subprocess.check_output
 co.subprocess.check_output=lambda args,**kw:('0, gpu-0\n' if 'pid,gpu_uuid' in args[-2] else ''.join(f'{i}, 0\n' for i in range(8)))
 busy=co.stage('C','smoke',[object()]);check('each_stage_checks_no_compute_even_with_locks',busy['status']=='WAIT_PREVIOUS_GPU_PROCESS_EXIT' and not (r/'training/C/smoke/SPAWN.json').exists())
 co.subprocess.check_output=original_query
 # The first invariant is all stage1 job terminals before any resource policy mutation.
 fixture_jobs=[dict(name='j'+str(i)) for i in range(22)]
 co.stage1_jobs=lambda:fixture_jobs;co.selection=lambda group:None;co.E=root
 (root/'validation/four_tweaks_20261031/admission').mkdir(parents=True)
 c.once(root/'validation/four_tweaks_20261031/admission/ADMITTED.json',dict(status='ADMITTED'))
 c.atomic(q/'runtime/state.json',dict(jobs={j['name']:{'status':'COMPLETE'} for j in fixture_jobs[:-1]}))
 phase,locks=co.once_cycle({},[]);check('all22_terminal_required',phase=='WAIT_ALL22_A_PHASE1_TERMINAL')
 c.atomic(q/'runtime/state.json',dict(jobs={j['name']:{'status':'COMPLETE'} for j in fixture_jobs}))
 c.once(r/'selections/I1.json',dict(status='NO_ELIGIBLE_ALPHA',selected=None));c.once(r/'selections/I2.json',dict(status='TECHNICAL_INCOMPLETE',selected=None))
 co.variant_done=lambda:(True,{'status':'fixture'});drain=[];co.set_drain=lambda enabled:drain.append(enabled);co.emit=lambda *a,**kw:None
 calls=[]
 def fake_stage(arm,phase,locks):
  calls.append((arm,phase))
  if arm=='C':
   return c.once(r/'training'/arm/phase/'TERMINAL.json',dict(status='FAILED'))
  return dict(status='RUNNING')
 co.stage=fake_stage
 phase,_=co.once_cycle({},[object()]);check('C_failure_does_not_block_D',phase=='TRAINING_D_smoke' and calls==[('C','smoke'),('D','smoke')] and c.read(r/'training/C/train/TERMINAL.json')['status']=='SKIPPED')
 check('science_noeligible_does_not_gate_training',drain==[True])
 # Shared GPU flock descriptors stay held by a finite child if coordinator dies.
 p=root/'lock';f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 code='import os,time;os.fstat(int(os.environ["TEST_FD"]));time.sleep(1)'
 child=subprocess.Popen(['/usr/bin/python3','-c',code],pass_fds=(f.fileno(),),env=dict(os.environ,TEST_FD=str(f.fileno())))
 f.close();g=p.open('a');blocked=False
 try:fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:blocked=True
 child.wait();fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB);g.close()
 check('inherited_lock_survives_parent_close',blocked)
real=Path(__file__).resolve().parents[2]
value=dict(status='PASS',checks=checks,actual_GPU_used=False,actual_queue_modified=False,temporary_fixture_only=True)
c.once(real/'validation/four_tweaks_20261031/FOLLOWUP_CPU_ACCEPTANCE_R4.json',value)
print(json.dumps(value,indent=2))
