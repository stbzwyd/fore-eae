"""One retained technical retry for first-task data-factory wrapper failures."""
def refresh(job,root,common,host,ready,previous):
 directory=root/'jobs'/job['name'];authorization=common.read(directory/'DATA_FACTORY_TECHNICAL_RETRY.json')
 if not (job.get('task')=='adjust_bottle' and job.get('model') in ('expanded_plain','expanded_bn')
         and authorization.get('job')==job['name'] and authorization.get('retry_attempt')==1
         and authorization.get('checkpoint')==job['checkpoint']):
  return previous(job)
 terminal=common.read(directory/'TERMINAL.json')
 if terminal:return terminal
 run=directory/'attempt1';started=common.read(run/'STARTED.json');exited=common.read(run/'EXIT.json')
 if exited:
  summary=common.read(job['summary']);complete=exited.get('returncode')==0 and summary.get('valid_complete',False)
  terminal=dict(status='COMPLETE' if complete else 'FAILED',utc=common.utc(),host=started.get('host'),gpu=started.get('gpu'),
   attempt=1,exit=exited,summary=summary,technical_retry='data_factory_unwrap_once',prior_failed_attempt=0,logs_retained=True)
  common.atomic(directory/'TERMINAL.json',terminal);return terminal
 if started:
  if started.get('host')==host and not common.command_alive(run):common.atomic(run/'EXIT.json',dict(returncode=None,utc=common.utc(),reason='Owned historical50 retry runner disappeared'))
  return dict(status='RUNNING',host=started.get('host'),gpu=started.get('gpu'),owner=started.get('owner'),attempt=1,summary=common.read(job['summary']))
 return dict(status='PENDING' if ready(job) else 'WAIT_VERIFIED_CHECKPOINT',attempt=1,technical_retry='data_factory_unwrap_once',prior_failed_attempt=0)
