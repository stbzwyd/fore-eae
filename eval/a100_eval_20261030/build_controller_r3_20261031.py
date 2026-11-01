from pathlib import Path
H=Path(__file__).resolve().parent
src=(H/'controller_r2.py').read_text()
src=src.replace("str(HERE/'runner.py') if str(HERE/'runner.py') in argv else None", "next((str(HERE/n) for n in ('runner_r2.py','runner.py','launch_r2.py') if str(HERE/n) in argv),None)")
src=src.replace("runner=ident(p.pid),gpu=gpu", "runner=dict(ident(p.pid),script=str(RUNNER)),gpu=gpu")
src=src.replace("atomic(d/'TERMINAL.json',rec)", "atomic(d/'TERMINAL_R3.json',rec)")
extra='''
def attempt_order(folder):
 return int(folder.name.removeprefix('attempt'))
def reconcile_attempts(state,formal):
 """Correct the old wrapper's false exit reports using durable native evidence.

 The earliest valid attempt is always primary; score never enters selection.
 Extra retries stay visible and may finish, but cannot replace the primary.
 """
 for registered in formal:
  base=WORK/'attempts'/registered['name']
  candidates=[]
  for d in sorted(base.glob('attempt*'),key=attempt_order):
   if not (d/'job.json').is_file():continue
   actual=read(d/'job.json');ex=read(d/'EXIT.json');live=live_attempt(d);summary=None
   if ex.get('returncode')==0:
    try:summary=check(actual)
    except ValueError:pass
   if summary is not None or live:
    candidates.append((d,actual,summary,live))
  if not candidates:continue
  d,actual,summary,live=candidates[0]
  prior=state['jobs'].get(registered['name'],{})
  gpu=None
  if live:
   a=live['argv']
   for flag in ('--gpu','--gpus'):
    if flag in a:
     try:gpu=int(a[a.index(flag)+1])
     except (ValueError,IndexError):pass
  corrected=dict(status='COMPLETE' if summary is not None else 'RUNNING',attempt=attempt_order(d),
    attempt_dir=str(d),runner=live,gpu=gpu,actual_name=actual['name'],
    primary_attempt_policy='earliest valid native attempt, independent of score',
    extra_attempts=[str(x[0]) for x in candidates[1:]],
    adopted_native_without_runner=bool(live and live.get('native_without_runner')))
  if summary is not None:corrected.update(summary=summary,finished_utc=now())
  else:corrected['started_utc']=prior.get('started_utc',now())
  signature=(prior.get('status'),prior.get('attempt_dir'),prior.get('actual_name'))
  target=(corrected['status'],corrected['attempt_dir'],corrected['actual_name'])
  if signature!=target:
   stamp=str(time.time_ns());receipt=WORK/'reconciliation_r3'/('correction_'+stamp+'.json')
   atomic(receipt,dict(utc=now(),job=registered['name'],previous=prior,reconciled=corrected,
                      reason='old runner_r2 exec argv race; native outputs preserved'))
   corrected['reconciliation_receipt']=str(receipt)
  else:
   for k in ('started_utc','finished_utc','reconciliation_receipt'):
    if k in prior:corrected[k]=prior[k]
  state['jobs'][registered['name']]=corrected
  collect(d/'registry.json',actual,'COMPLETE' if summary is not None else 'RUNNING',d)
  for extra_d,extra_actual,extra_summary,extra_live in candidates[1:]:
   collect(extra_d/'registry.json',extra_actual,'DUPLICATE_COMPLETE' if extra_summary is not None else 'DUPLICATE_RUNNING',extra_d)
'''
src=src.replace('def run():',extra+'\ndef run():')
src=src.replace("for smoke_job in [j for j in manifest['jobs'] if j.get('smoke')]:", "reconcile_attempts(state,formal)\n   for smoke_job in [j for j in manifest['jobs'] if j.get('smoke')]:")
src=src.replace("WORK/'state.json',state)\n   if complete:return 0", "WORK/'state.json',state)\n   if complete and any(live_attempt(d) for j in formal for d in (WORK/'attempts'/j['name']).glob('attempt*')):\n    state['phase']='WAIT_EXISTING_DUPLICATE_COMPLETION';atomic(WORK/'state.json',state);time.sleep(15);continue\n   if complete:return 0")
# Keep the old supervisor callable but the new guardian invokes --run only.
with (H/'controller_r3.py').open('x') as f:f.write(src)
keeper=(H/'keeper_r3.py').read_text().replace('import controller_r2 as r','import controller_r3 as r').replace("'keeper_r3.lock'","'keeper_r4.lock'").replace("'keeper_r3.json'","'keeper_r4.json'").replace("HERE/'controller_r2.py'","HERE/'controller_r3.py'").replace("role+'_r3_'","role+'_r4_'")
with (H/'keeper_r4.py').open('x') as f:f.write(keeper)
