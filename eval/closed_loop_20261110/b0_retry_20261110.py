"""Exactly one retained technical retry for the two B0 variant mismatch failures."""
def refresh(job,root,common,host,ready,previous):
 directory=root/'jobs'/job['name'];authorization=common.read(directory/'B0_BASE_TECHNICAL_RETRY.json')
 if not (job.get('model')=='B0' and authorization.get('job')==job['name'] and authorization.get('retry_attempt')==1
         and authorization.get('checkpoint')==job['checkpoint'] and authorization.get('new_variant')=='base'):
  return previous(job)
 terminal=common.read(directory/'TERMINAL.json')
 if terminal:return terminal
 run=directory/'attempt1';started=common.read(run/'STARTED.json');exited=common.read(run/'EXIT.json')
 if exited:
  summary=common.read(job['summary']);complete=exited.get('returncode')==0 and summary.get('valid_complete',summary.get('complete',False))
  terminal=dict(status='COMPLETE' if complete else 'FAILED',utc=common.utc(),host=started.get('host'),gpu=started.get('gpu'),
   attempt=1,exit=exited,summary=summary,technical_retry='B0_check_to_base_once',prior_failed_attempt=0,logs_retained=True)
  common.atomic(directory/'TERMINAL.json',terminal);return terminal
 if started:
  if started.get('host')==host and not common.command_alive(run):common.atomic(run/'EXIT.json',dict(returncode=None,utc=common.utc(),reason='Owned B0 retry runner disappeared'))
  return dict(status='RUNNING',host=started.get('host'),gpu=started.get('gpu'),owner=started.get('owner'),attempt=1,summary=common.read(job['summary']))
 return dict(status='PENDING' if ready(job) else 'WAIT_VERIFIED_CHECKPOINT',attempt=1,technical_retry='B0_check_to_base_once',prior_failed_attempt=0)
