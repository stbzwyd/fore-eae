"""New static four-model E0/E1 chain, after the old H20-4 queues are idle.

Reuses frozen Recovery/Factory workers and exact scientific protocols. Resource
retirement preserves failed old claims; terminal does not mean scientific PASS.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import g4_keeper as keeper
import recovery_20261026 as recovery
import motion_handoff_20261026 as handoff

ROOT=handoff.ROOT
OLD=ROOT/'validation/recovery_20261026'
CHAIN=handoff.CHAIN
LEGACY=recovery.legacy


def jobs():
    result=[]
    for kind,rep in [('e0',0),('e1',0),('e1',1)]:
        for exp in handoff.ORDER:
            tag='motion_v2'+('control' if '_control_' in exp else 'push')+'s'+exp[-2:]
            name=('e0_' if kind=='e0' else ('e1r1_' if rep else 'e1_'))+tag+('_dev8' if kind=='e0' else '_exec25_dev8')
            result.append(dict(kind=kind,replicate=rep,exp=exp,name=name,checkpoint=str(handoff.checkpoint(exp))))
    return result


def old_terminal(config):
    """All registered old claims must be terminal, both controllers idle."""
    failed=[];values=[]
    for slot in config['old_slots']:
        state=Path(slot['state_dir']);heartbeat=LEGACY.read(state/'heartbeat.json')
        if heartbeat.get('phase')!='queue_complete' or heartbeat.get('active') is not None:raise handoff.Pending('Old slot still active: '+slot['name'])
        old_jobs=json.loads(Path(slot['jobs']).read_text())
        for job in old_jobs:
            claim=LEGACY.read(OLD/'job_claims'/(job['name']+'.json'))
            if claim.get('status') not in ('COMPLETE','FAILED') or claim.get('job')!=job:raise handoff.Pending('Old job not terminal: '+job['name'])
            if claim['status']=='FAILED':failed.append(dict(slot=slot['name'],name=job['name'],error=claim.get('error')))
        values.append(dict(slot=slot,heartbeat=heartbeat))
    return values,failed


def owned_identity(info,slot,kind):
    if not info or info['uid']!=os.getuid():return False
    argv=info['argv']
    if kind=='keeper':return str(ROOT/'eval/g4_keeper.py') in argv and any(n in argv for n in slot['keeper_names']) and str(Path(slot['state_dir'])/'heartbeat.json') in argv
    return any(str(ROOT/'eval'/n) in argv for n in ('recovery_20261026.py','recovery_20261026_v2.py')) and '--state-dir' in argv and argv[argv.index('--state-dir')+1]==slot['state_dir'] and '--jobs' in argv and argv[argv.index('--jobs')+1]==slot['jobs'] and '--gpus' in argv and argv[argv.index('--gpus')+1]==slot['gpus']


def retire_idle(config,directory,progress):
    values,failed=old_terminal(config);parents=[];controllers=[];recorded_controllers=[]
    for item in values:
        slot=item['slot']
        for name in slot['keeper_names']:
            path=ROOT/'validation/keepers'/name/'state.json'
            if not path.is_file():continue
            state=handoff.read(path);old=state.get('keeper_identity')
            if old and keeper.same_process(old,keeper.identity(old['pid'])):
                if not owned_identity(old,slot,'keeper'):raise LEGACY.Review('Old keeper ownership differs')
                parents.append(old)
            child=state.get('child')
            if child and owned_identity(child,slot,'controller'):recorded_controllers.append(child)
            if child and keeper.same_process(child,keeper.identity(child['pid'])):
                if not owned_identity(child,slot,'controller'):raise LEGACY.Review('Old controller ownership differs')
                descendants=[p for p in LEGACY.process_ids(child['pid']) if p!=child['pid'] and keeper.identity(p) and keeper.identity(p)['state'] not in ('Z','X')]
                if descendants:raise handoff.Pending('Old idle controller still has child processes')
                controllers.append(child)
        live=keeper.identity(item['heartbeat']['pid'])
        if live and live['state'] not in ('Z','X') and not any(p['pid']==live['pid'] for p in controllers):
            reused=any(p['pid']==live['pid'] and p['start_ticks']!=live['start_ticks'] for p in recorded_controllers)
            if not reused:raise LEGACY.Review('Live old heartbeat PID is not a pinned keeper child')
    directory.mkdir(parents=True,exist_ok=True)
    intent=directory/('retirement_intent_'+str(time.time_ns())+'.json')
    handoff.core.atomic_json(intent,dict(status='IDLE_TERMINAL_RESOURCE_HANDOFF',old_failed_jobs=failed,scientific_result_complete=not failed,keepers=parents,controllers=controllers,utc=LEGACY.now()))
    # Prevent respawn first. Signal only pinned identities with pidfds.
    for label,records in [('keeper',parents),('controller',controllers)]:
        if label=='controller':old_terminal(config)
        for old in records:
            keeper.signal_exact(old,signal.SIGTERM);deadline=time.monotonic()+15
            while keeper.same_process(old,keeper.identity(old['pid'])) and time.monotonic()<deadline:progress('retiring_old_'+label);time.sleep(.25)
            if keeper.same_process(old,keeper.identity(old['pid'])):keeper.signal_exact(old,signal.SIGKILL)
            if keeper.same_process(old,keeper.identity(old['pid'])):raise handoff.Pending('Old exact process has not exited')
    result=dict(status='RETIRED_OWN_IDLE_PROCESSES',utc=LEGACY.now(),old_failed_jobs=failed,scientific_result_complete=not failed,intent=str(intent))
    handoff.core.atomic_json(directory/'retirement.json',result);return result


def backend_inventory(config):
    specification=ROOT/'training/g4_source_receipt.json'
    if handoff.raw_sha(specification)!=config['legacy_source_receipt_sha256']:raise LEGACY.Review('Frozen original v2 backend receipt changed')
    value=handoff.read(specification)
    if len(value['files'])!=80:raise LEGACY.Review('Expected exact80 original v2 model files')
    return {'code/'+name:sha for name,sha in value['files'].items()}


def backend_matches(config):
    matched=all((ROOT/name).is_file() and handoff.raw_sha(ROOT/name)==sha for name,sha in backend_inventory(config).items())
    # Registry is display metadata in Factory; static jobs never use discovery.
    return matched and handoff.raw_sha(ROOT/'eval/g4_ns03_registry.py')==config['evaluation_registry_sha256']


class MotionRecovery(recovery.Recovery):
    def __init__(self,args,config,gpu_locks):
        self.config=config;self.gpus=list(range(8));self.jobs=jobs();self.shared=CHAIN/'job_claims';self.shared.mkdir(parents=True,exist_ok=True);self.gpu_locks=gpu_locks
        LEGACY.Factory.__init__(self,args)
        self.loaded_runtime.update(motion_experiments=list(handoff.ORDER),motion_chain_config_sha256=handoff.raw_sha(args.config),sampler='original_E0/E1_protocol',port_base=63500)
    def checkpoint_ready(self,job):
        if not backend_matches(self.config):raise LEGACY.Review('Frozen phase2 inference backend changed')
        missing=handoff.NFS/(job['exp']+'.UNAVAILABLE.json')
        if missing.is_file():
            value=handoff.read(missing)
            if value.get('exp')!=job['exp'] or value.get('status')!='FAILED_NATIVE_TRAINING' or value.get('training_plan_sha256')!=handoff.PLAN_SHA:raise LEGACY.Review('Invalid source failure marker')
            raise LEGACY.Review('Native training failed; this evaluation remains scientifically missing')
        marker=handoff.PROOFS/(job['exp']+'.json')
        if not marker.is_file():return False
        proof=handoff.read(marker);path=handoff.PROOFS/(job['exp']+'.manifest.json')
        if proof.get('manifest_path')!=str(path) or proof.get('checkpoint_dir')!=job['checkpoint']:raise LEGACY.Review('Motion checkpoint proof points outside registered target')
        raw=path.read_bytes();value=handoff.manifest(raw,job['exp']);sha=handoff.raw_sha(path)
        if proof.get('manifest_sha256')!=sha or not handoff.core.proof_unchanged(marker,value,sha):raise LEGACY.Review('Motion checkpoint no longer has verified full inventory')
        return True
    def job(self,job):
        output=ROOT/'eval/results'/job['name'];rep=job['replicate'];kind=job['kind']
        command=[LEGACY.JAX,ROOT/'eval/g4_eval_h20.py','--launch-eval','--name',job['name'],'--checkpoint',job['checkpoint'],'--variant','check','--arm','step' if kind=='e0' else 'fixed','--execute','25','--replicate',str(rep),'--tasks','@dev_8.txt','--episodes','0-19','--gpus','0,1,2,3,4,5,6,7','--sims-per-gpu','2','--port-base','63500','--max-retries','3']
        if kind=='e0':command.extend(['--expert-source',ROOT/'eval/results/e0_b0_dev8'])
        self.stage(job['name'],command,lambda:LEGACY.eval_complete(job['name'],kind,job['checkpoint'],rep),outputs=[output],gpu=True,env={'G4_LOG_HOOK_DIR':str(self.hook_dir),'G4_EVAL_LOG_DIR':str(output/'logs/runtime')})
        if kind=='e0':
            report=output/'report.json';self.stage(job['name']+'_report',[LEGACY.SIM,ROOT/'eval/step_e0_report.py','--name',job['name'],'--json',report],lambda:LEGACY.e0_report_complete(report,job['name']),outputs=[report],log_override=output/'report.txt')
    def analyze(self,kind):
        needed=[j for j in self.jobs if j['kind']==kind]
        try:
            for job in needed:LEGACY.eval_complete(job['name'],kind,job['checkpoint'],job['replicate'])
        except (LEGACY.Pending,LEGACY.Review,ValueError,KeyError,OSError):return
        label='motion_phase2_'+kind+'_analysis';intent=self.args.state_dir/(label+'.intent.json')
        if intent.exists():facts=handoff.read(intent)
        else:
            output=CHAIN/'analyses'/(label+'_'+str(time.time_ns())+'.json');facts=dict(output=str(output),script='motion_confirm_20261026.py' if kind=='e0' else 'motion_e1_20261026.py');handoff.core.atomic_json(intent,facts)
        output=Path(facts['output'])
        def check():
            value=LEGACY.read(output)
            if not isinstance(value.get('status'),str):raise LEGACY.Review('Motion CPU analysis has no status')
            return dict(files=[output],status=value['status'],scientific_complete=value['status'] not in ('WAITING_DATA','WAIT_PROTOCOL_REVIEW'))
        try:self.stage(label,[LEGACY.SIM,ROOT/'eval'/facts['script'],'--output',output],check,outputs=[output])
        except (LEGACY.Pending,LEGACY.Review,ValueError,KeyError,OSError,subprocess.SubprocessError) as error:self.errors[label]=str(error)
    def analysis_status(self):
        statuses={}
        for kind in ('e0','e1'):
            intent=self.args.state_dir/('motion_phase2_'+kind+'_analysis.intent.json')
            status='WAITING_DATA'
            if intent.is_file():
                output=Path(handoff.read(intent)['output'])
                if output.is_file():status=handoff.read(output).get('status','WAIT_PROTOCOL_REVIEW')
            statuses[kind]=status
        return statuses
    def run(self):
        while True:
            for job in self.jobs:
                claim=self.shared/(job['name']+'.json');previous=LEGACY.read(claim) if claim.is_file() else {}
                if previous.get('status') in ('COMPLETE','FAILED'):continue
                try:
                    if not self.checkpoint_ready(job):continue
                    LEGACY.atomic(claim,dict(status='RUNNING',pid=os.getpid(),utc=LEGACY.now(),job=job));self.job(job)
                    LEGACY.atomic(claim,dict(status='COMPLETE',utc=LEGACY.now(),job=job))
                except (LEGACY.Pending,LEGACY.Review,handoff.core.Invalid,subprocess.SubprocessError,ValueError,KeyError,OSError) as error:
                    LEGACY.atomic(claim,dict(status='FAILED',utc=LEGACY.now(),job=job,error=str(error),scientific_result_complete=False));self.errors[job['name']]=str(error)
                self.analyze('e0');self.analyze('e1')
                # Re-scan from E0 after every terminal attempt; never preempt a job.
                break
            self.analyze('e0');self.analyze('e1')
            states={j['name']:(LEGACY.read(self.shared/(j['name']+'.json')).get('status') if (self.shared/(j['name']+'.json')).exists() else 'WAIT_CHECKPOINT') for j in self.jobs}
            terminal=all(v in ('COMPLETE','FAILED') for v in states.values());complete=all(v=='COMPLETE' for v in states.values())
            analysis=self.analysis_status();analysis_complete=analysis['e0'] in ('POSITIVE','BELOW_MEANINGFUL_GAIN','INCONCLUSIVE') and analysis['e1']=='COMPLETE_PAIRED_E1'
            if terminal:
                for lock in self.gpu_locks:lock.close()
                self.gpu_locks=[]
            self.write('COMPLETE' if complete and analysis_complete else ('COMPLETE_WITH_FAILURES' if terminal else 'WAIT_CHECKPOINT'),jobs=states,evaluation_data_complete=complete,analysis_status=analysis,scientific_result_complete=complete and analysis_complete)
            time.sleep(30)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args();config=handoff.verify_config(a.config)
    if config['jobs']!=jobs():raise LEGACY.Review('Static motion E0/E1 whitelist differs')
    if not a.run:print(json.dumps(dict(status='PLAN',jobs=jobs(),writes=False),indent=2));return
    if socket.gethostname()!=handoff.HOSTS['importer']:raise LEGACY.Review('Motion evaluation is H20-4 only')
    a.state_dir=CHAIN/'evaluation_h204';a.status=a.state_dir/'heartbeat.json';a.poll_seconds=20;a.port_base=63500
    a.state_dir.mkdir(parents=True,exist_ok=True)
    def waiting(phase,**v):LEGACY.atomic(a.status,dict(phase=phase,pid=os.getpid(),utc=LEGACY.now(),active=None,**v))
    while True:
        try:
            if not backend_matches(config):raise handoff.Pending('Original v2 legacy80/registry source is not the frozen backend; no model edits or GPU launch')
            retire_idle(config,a.state_dir,waiting);break
        except (handoff.Pending,LEGACY.Pending) as error:waiting('WAIT_OLD_QUEUES_OR_BACKEND',reason=str(error));time.sleep(30)
    while True:
        locks=[]
        try:
            for gpu in range(8):
                lock=(OLD/('gpu'+str(gpu)+'.lock')).open('a');handoff.core.fcntl.flock(lock,handoff.core.fcntl.LOCK_EX|handoff.core.fcntl.LOCK_NB);locks.append(lock)
            MotionRecovery(a,config,locks).run();return
        except BlockingIOError:
            for lock in locks:lock.close()
            waiting('WAIT_SHARED_GPU_LOCKS');time.sleep(30)



if __name__=='__main__':main()
