"""H20-3-only fixed-budget queue. Default plan is stdlib-only and read-only."""
import argparse
from bisect import bisect_right
from collections import Counter
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXPECTED_HOST='dsw-256310-866b558db4-kvnfm'
PINS={'training/motion_training_20261026/plan.json':'3cd793189f4c25bad904df452422b3b5f0275c766f2e3c025484b5732454d316',
      'training/motion_training_20261026/b0_initialization_manifest.json':'bd81c63483ca87b96cc247593056fd006296b460bb2e8cfd05ca9bb18496dbab',
      'training/eae_data_variant.py':'8f2fc58d4f6ae66ce1b3d25b995314427ecbc403c9ff36764130d22569702983',
      'training/motion_smoke_audit.py':'2c64cc11004a9665048d8c5eca95111973ca3e290b7c80d50b75f5d59eeac95b',
      'training/eae_config.py':'74a740f7855f667724b619711cb0585849300c3357d82a3f57491cb7c55f404c',
      'training/g4_source_receipt.json':'efe94d5cc27b78c7cc9506b9b12f89f11d858239b4c08f52b50082d09d4a0a2b'}
BASE_REFERENCE_SHA='fb47c8d06e17cfeb7d4968a6945ce5700ed54a3b8c19f526a34f2995f516cc14'
ORDER_SHA='d1463bbda1097ab3e7e308225c4d488df19947c611bc6d91a93232eac5b0efc5'
CF_DESCRIPTOR_SHA='e2556bfb67f61a17efa7b65c34dd67679b35c44f9f2aece03a3077ede4241c09'
COMBINED_DESCRIPTOR_SHA='f89c8e5bcf5a753b7e6c6ff6afcd0c2d6071c66efc66f356777eba659b0218a9'

class Wait(Exception):pass
class Review(Exception):pass
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.partial')
    with t.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def digest(p,beat=None):
    h=hashlib.sha256();count=0;last=time.monotonic()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b);count+=len(b)
            if beat and time.monotonic()-last>5:beat(str(p),count);last=time.monotonic()
    if beat:beat(str(p),count)
    return h.hexdigest()
def identity(pid):
    p=Path('/proc')/str(pid)
    try:
        s=(p/'stat').read_text().rsplit(')',1)[1].split()
        if s[0] in ('Z','X'):return None
        return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,
                    argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v])
    except (FileNotFoundError,ProcessLookupError):return None
def same(old):return bool(old and identity(old['pid'])==old)
def signal_exact(old,sig):
    if not old or old.get('uid')!=os.getuid() or not same(old):return False
    try:fd=os.pidfd_open(old['pid'])
    except ProcessLookupError:return False
    try:
        if not same(old):return False
        signal.pidfd_send_signal(fd,sig);return True
    finally:os.close(fd)
def find_exact(command):
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:v=identity(int(p.name))
        except (OSError,ValueError):continue
        if v and v['uid']==os.getuid() and v['argv']==command:found.append(v)
    if len(found)>1:raise Review('multiple exact owned trainer runners; no duplicate launch')
    return found[0] if found else None
def stop_tree(old):
    """Pidfds pin every own-session member; a reused trainer PID is never signalled."""
    if not same(old) or old['uid']!=os.getuid():raise Review('trainer identity changed; no signal sent')
    if os.getsid(old['pid'])!=old['pid']:raise Review('trainer runner is not its own session')
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                v=identity(int(p.name))
                if v and v['pid']!=old['pid'] and v['uid']==os.getuid() and os.getsid(v['pid'])==old['pid']:
                    signal_exact(v,sig)
            except (OSError,ValueError):continue
        signal_exact(old,sig)
        if sig==signal.SIGTERM:time.sleep(2)
def metrics(path):
    text=Path(path).read_text(errors='replace') if Path(path).is_file() else '';rows={}
    if re.search(r'CUDA_ERROR_OUT_OF_MEMORY|RESOURCE_EXHAUSTED|out of memory|Traceback \(most recent call last\):|Fatal Python error',text,re.I):
        raise Review('trainer OOM/exception; preserve recipe and failed artifacts')
    for m in re.finditer(r'Step (\d+): ([^\r\n]+)',text):
        values={k:float(v) for k,v in re.findall(r'(\w+)=([+\-\w.eE]+)',m[2])}
        if not values or not all(math.isfinite(v) for v in values.values()):raise Review('non-finite metrics at step '+m[1])
        rows[int(m[1])]=values
    return rows

class Queue:
    def __init__(self,plan):
        self.plan=plan;self.state_path=HERE/'state.json';self.locks=[];self.last_verify_beat=0;self.checked_stats={}
        self.state=read(self.state_path) if self.state_path.is_file() else {'jobs':{},'smoke':None}
    def write(self,phase,**kw):
        self.state.update(phase=phase,pid=os.getpid(),heartbeat_utc=now(),**kw);atomic(self.state_path,self.state)
    def progress(self,path,count):
        if time.monotonic()-self.last_verify_beat>5:
            self.write('VERIFYING_DATA',verified_path=path,verified_bytes=count);self.last_verify_beat=time.monotonic()
    def hash(self,path):return digest(path,self.progress)
    def check_file(self,path,size,sha):
        before=Path(path).stat()
        if before.st_size!=size or self.hash(path)!=sha:raise Review('full file SHA/size differs: '+str(path))
        after=Path(path).stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise Review('file changed during verification')
        value=[after.st_size,after.st_mtime_ns];self.checked_stats[str(Path(path))]=value;return value
    def pins(self):
        for name,value in PINS.items():
            if self.hash(ROOT/name)!=value:raise Review('frozen source/plan differs: '+name)
        source=read(ROOT/'training/g4_source_receipt.json')
        if len(source['files'])!=80:raise Review('expected 80 portable model source files')
        files={'code/'+name:value for name,value in source['files'].items()};files.update(PINS)
        for name in ('queue.py','trainer_runner.py'):
            files['training/motion_training_20261026/'+name]=self.hash(HERE/name)
        for name,value in files.items():
            if self.hash(ROOT/name)!=value:raise Review('model/source differs: '+name)
        return files
    def verified(self,path):
        if not Path(path).is_file():raise Wait('missing READY: '+str(path))
        value=read(path)
        if value.get('status')!='PASS' or value.get('verified') is not True:raise Wait('READY lacks PASS + verified: '+str(path))
        return value
    def cf(self,path,descriptor_sha):
        value=self.verified(path)
        filename='combined_motion_20261026.json' if descriptor_sha==COMBINED_DESCRIPTOR_SHA else value['data_id']+'.json'
        descriptor=ROOT/'transfers/h20_training_public_20261026/data_descriptors'/filename
        if self.hash(descriptor)!=descriptor_sha:raise Review('frozen CF descriptor differs')
        expected=read(descriptor)
        if set(value['files'])!={'images.npy','state.npy','segments.json','summary.json'} or value['files']!=expected['files']:
            raise Review('CF exact four-file manifest differs')
        for name,item in value['files'].items():
            p=Path(path).parent/name
            self.check_file(p,item['bytes'],item['sha256'])
        return value
    def finalize_base(self,path):
        if not path.is_file():return
        value=read(path)
        if value.get('status')!='PASS' or value.get('verified') is True:return
        state=ROOT/'transfers/h20_training_public_20261026/conversion_state'
        if not (state/'keeper_heartbeat.json').is_file() or read(state/'keeper_heartbeat.json').get('status')!='COMPLETE':return
        source=ROOT/'transfers/h20_training_public_20261026/finalize_base_ready.py'
        if self.hash(source)!='6fa5581ac8ef01be1ff0286342759e77b1115b4229f276db50ec477f3c783859':raise Review('base finalizer source differs')
        self.write('FINALIZING_BASE_READY')
        subprocess.run([sys.executable,str(source),'--execute'],check=True,capture_output=True,timeout=120)
    def make_release(self):
        g=self.plan['gates'];paths=[Path(g[k]) for k in ('base_data_ready','original_cf_ready','combined_cf_ready')]
        self.finalize_base(paths[0])
        base=self.verified(paths[0]);self.verified(paths[1]);self.verified(paths[2])
        if COMBINED_DESCRIPTOR_SHA.startswith('PENDING'):raise Wait('final combined CF descriptor not pinned')
        code=self.pins();dataset=Path(base['dataset_root']);home=paths[0].parent/'lerobot'
        if (base['episodes'],base['frames'],base['lerobot_home'],base['repo_id'])!=(2500,549787,str(home),'fore/robotwin2_clean50x50_official_pi05'):
            raise Review('base semantic panel/root differs')
        if dataset!=home/base['repo_id']:raise Review('base READY does not identify the consumed dataset root')
        source_path=Path(base['source_identity_manifest_path']);candidate_path=Path(base['candidate_identity_manifest_path'])
        if self.hash(source_path)!=BASE_REFERENCE_SHA or base['source_identity_manifest_sha256']!=BASE_REFERENCE_SHA or self.hash(candidate_path)!=base['candidate_identity_manifest_sha256']:
            raise Review('base identity proofs differ')
        source,candidate=read(source_path),read(candidate_path);info=read(dataset/'meta/info.json')
        if source['source_order_sha256']!=ORDER_SHA or base['source_order_sha256']!=ORDER_SHA or source['num_episodes']!=2500 or source['num_frames']!=549787:
            raise Review('base frozen source order differs')
        if candidate['status']!='PASS' or len(candidate['files'])!=2500 or not all(candidate.get(k) is True for k in ('all_training_columns_exact','all_episode_metadata_stats_exact','global_metadata_exact')):
            raise Review('base semantic verification incomplete')
        tasks=[json.loads(l) for l in (dataset/'meta/tasks.jsonl').read_text().splitlines() if l]
        if canonical(info)!=source['info_metadata_sha256'] or canonical(tasks)!=source['tasks_metadata_sha256']:
            raise Review('base global metadata differs')
        episodes=[json.loads(l) for l in (dataset/'meta/episodes.jsonl').read_text().splitlines() if l]
        episode_stats=[json.loads(l) for l in (dataset/'meta/episodes_stats.jsonl').read_text().splitlines() if l]
        if len(episodes)!=2500 or len(episode_stats)!=2500:raise Review('base episode metadata panel incomplete')
        for i,(actual,expected) in enumerate(zip(candidate['files'],source['episodes'])):
            if actual['episode_index']!=i or expected['episode_index']!=i or actual['content_sha256']!=expected['content_sha256']:
                raise Review('base episode semantic identity differs')
            if canonical(episodes[i])!=expected['episode_metadata_sha256'] or canonical(episode_stats[i])!=expected['episode_stats_sha256']:
                raise Review('base episode metadata/stats differ')
            p=dataset/info['data_path'].format(episode_chunk=i//info['chunks_size'],episode_index=i)
            self.check_file(p,actual['file_bytes'],actual['file_sha256'])
        original=self.cf(paths[1],CF_DESCRIPTOR_SHA);combined=self.cf(paths[2],COMBINED_DESCRIPTOR_SHA)
        if (original['frames'],original['segments'])!=(73955,1517) or (combined['frames'],combined['segments'],combined['positive_pairs'],combined['motion_frames'])!=(82800,1627,55,8845):
            raise Review('CF exact panel counts differ')
        if combined.get('train_only') is not True or combined.get('legacy_sampler_unchanged') is not True or combined.get('total_cf_fraction')!=.25:
            raise Review('combined CF sampler/train-only gate differs')
        parents=combined['parent_ready_sha256']
        if parents.get(str(paths[1].parent))!=self.hash(paths[1]) or len(parents)!=2:raise Review('combined CF parent binding differs')
        for parent,value in parents.items():
            if self.hash(Path(parent)/'DATA_READY.json')!=value:raise Review('combined CF parent changed')
        audit=Path(combined['exposure_audit_path'])
        if self.hash(audit)!=combined['exposure_audit_sha256']:raise Review('legacy exposure audit differs')
        descriptor=read(ROOT/'transfers/h20_training_public_20261026/data_descriptors/combined_motion_20261026.json')
        if descriptor['exposure_audit_sha256']!=combined['exposure_audit_sha256']:raise Review('exposure audit is not the frozen descriptor audit')
        stats={}
        for directory in (dataset,paths[1].parent,paths[2].parent):
            for p in directory.rglob('*'):
                if p.is_file():s=p.stat();stats[str(p)]=[s.st_size,s.st_mtime_ns]
        b0=read(HERE/'b0_initialization_manifest.json');init=Path(self.plan['recipes'][0]['argv'][self.plan['recipes'][0]['argv'].index('--init-params')+1])
        params={item['path'] for item in b0['files'] if item['role']=='B0_INIT_PARAMS'}
        if len(b0['files'])!=18 or len(params)!=16 or params!={str(p) for p in init.rglob('*') if p.is_file()}:raise Review('B0 parameter file inventory differs')
        for item in b0['files']:stats[item['path']]=self.check_file(item['path'],item['bytes'],item['sha256'])
        for name,value in self.checked_stats.items():
            stat=Path(name).stat()
            if [stat.st_size,stat.st_mtime_ns]!=value:raise Review('verified file changed before release: '+name)
        proofs={str(p):self.hash(p) for p in paths+[source_path,candidate_path,audit]}
        proofs.update({str(Path(parent)/'DATA_READY.json'):value for parent,value in parents.items()})
        return dict(status='PASS',verified=True,created_utc=now(),plan_sha256=PINS['training/motion_training_20261026/plan.json'],
          data_proofs=proofs,code_sha256=code,data_stat_identity=stats,b0_initialization_manifest_sha256=PINS['training/motion_training_20261026/b0_initialization_manifest.json'],
          source_param_sha_method=b0['source_param_sha_method'],h20_initialization_full_sha_verified=True,
          exposure_audit_path=str(audit),exposure_audit_sha256=self.hash(audit),source_reference_sha256=BASE_REFERENCE_SHA,
          candidate_identity_manifest_sha256=self.hash(candidate_path),sampler='LEGACY_UNCHANGED',production_initialization='fresh B0/30000')
    def validate_release(self,release):
        if release.get('status')!='PASS' or release.get('verified') is not True:raise Review('release is unverified')
        if self.hash(HERE/'plan.json')!=release['plan_sha256']:raise Review('plan changed')
        for name,value in release['code_sha256'].items():
            if self.hash(ROOT/name)!=value:raise Review('source changed: '+name)
        for name,value in release['data_proofs'].items():
            if self.hash(name)!=value:raise Review('READY changed: '+name)
        for name,value in release['data_stat_identity'].items():
            s=Path(name).stat()
            if [s.st_size,s.st_mtime_ns]!=value:raise Review('verified data changed: '+name)
    def evaluation_finished(self):
        failures=[]
        for slot in ('h203a','h203b'):
            queue=read(ROOT/'validation/recovery_20261026/deploy'/(slot+'.json'))
            for job in queue:
                p=ROOT/'validation/recovery_20261026/job_claims'/(job['name']+'.json')
                if not p.is_file():return False
                claim=read(p)
                if claim.get('status') not in ('COMPLETE','FAILED'):return False
                if claim['status']=='FAILED':failures.append(dict(name=job['name'],claim=str(p),error=claim.get('error'),scientific_result_complete=False))
            hb=read(ROOT/'validation/recovery_20261026'/slot/'heartbeat.json')
            if hb.get('active') or hb.get('phase')!='queue_complete':return False
        self.state['evaluation_terminal_failures']=failures
        return True
    def retire_idle_evaluation(self):
        if not self.evaluation_finished():raise Wait('evaluation resource gate not complete')
        for slot in ('h203a','h203b'):
            v=read(ROOT/'validation/keepers'/('recovery_20261026_'+slot)/'state.json')
            for old in (v.get('keeper_identity'),v.get('child')):
                if not old:continue
                pinned=dict(pid=old['pid'],ticks=old.get('ticks',old.get('start_ticks')),uid=old['uid'],argv=old['argv'])
                if identity(pinned['pid']) is None:continue
                if not same(pinned):raise Review('idle evaluation identity changed; no signal')
                if not any(slot in arg for arg in pinned['argv']):raise Review('unexpected idle evaluation command')
                signal_exact(pinned,signal.SIGTERM)
                for _ in range(100):
                    if not same(pinned):break
                    time.sleep(.1)
                else:raise Wait('idle evaluation process has not released GPU locks')
        self.state['evaluation_retired']=True;self.write('EVALUATION_RETIRED')
    def reserve_gpus(self):
        # Adoption is handled before this method; a live trainer never blocks its own adoption.
        rows=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True).stdout.splitlines()
        apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True).stdout.strip()
        if len(rows)!=8 or {int(r.split(',')[0]) for r in rows}!=set(range(8)) or any('H20' not in r for r in rows):raise Review('only exact eight H20 GPUs authorized')
        if apps or any(int(r.rsplit(',',1)[1])>=1024 for r in rows):return False
        xml=subprocess.run(['nvidia-smi','-q','-x'],check=True,capture_output=True,text=True).stdout
        if any(g.findall('processes/process_info') for g in ET.fromstring(xml).findall('gpu')):return False
        if self.locks:return True
        acquired=[]
        try:
            for i in range(8):
                f=(ROOT/'validation/recovery_20261026'/('gpu'+str(i)+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired.append(f)
        except BlockingIOError:
            f.close()
            for f in acquired:f.close()
            return False
        self.locks=acquired;return True
    def command(self,name,argv):
        directory=HERE/'jobs'/name;directory.mkdir(parents=True,exist_ok=True);path=directory/'command.json'
        if path.exists():
            if read(path)['argv']!=argv:raise Review('job command changed')
        else:atomic(path,dict(argv=argv,name=name,log=str(ROOT/'logs'/('train_'+name+'_20261026.log'))))
        return [sys.executable,'-u',str(HERE/'trainer_runner.py'),'--job-file',str(path)]
    def smoke_argv(self):
        argv=list(self.plan['recipes'][1]['argv']);argv[argv.index('--exp-name')+1]='motion_data_smoke_s42';argv+=['--smoke-steps','50'];return argv
    def adopt_active(self):
        for name,argv,smoke in [('motion_data_smoke_s42',self.smoke_argv(),True)]+[(r['name'],r['argv'],False) for r in self.plan['recipes']]:
            entry=self.state['jobs'].get(name);path=HERE/'jobs'/name/'command.json'
            if not path.exists() and not entry:continue
            command=self.command(name,argv);active=find_exact(command)
            if active:
                if entry and entry['status'] in ('COMPLETE','FAILED'):raise Review('terminal job has a live trainer')
                entry=entry or dict(status='RUNNING',command=command,log=read(path)['log'])
                entry['identity']=active;self.state['jobs'][name]=entry;self.write('ADOPTING_TRAINER',active=name)
                self.child(name,argv,smoke=smoke);return True
            if entry and entry['status'] not in ('COMPLETE','FAILED'):
                if (path.parent/'EXIT.json').exists():self.child(name,argv,smoke=smoke)
                else:
                    entry.update(status='FAILED',finished_utc=now(),error='prior intent has no live runner or durable exit receipt; no automatic retry')
                    self.write('CHILD_FAILED',active=None)
                return True
        return False
    def smoke_evidence(self,job):
        directory=job/'mixed_data';observer=read(directory/'observer.json')
        cf=Path(self.plan['recipes'][1]['argv'][self.plan['recipes'][1]['argv'].index('--cf-demos')+1])
        if (observer.get('protocol')!='motion_smoke_returned_batches_v1' or observer.get('audit_sha256')!=PINS.get('training/motion_smoke_audit.py') or
            observer.get('base_frames')!=549787 or observer.get('cf_frames')!=82800 or observer.get('mixture_length')!=round(549787/.75) or
            observer.get('cf_path')!=str(cf) or observer.get('cf_segments_sha256')!=self.hash(cf/'segments.json') or
            observer.get('rng_calls_added')!=0 or observer.get('sampler_unchanged') is not True):raise Review('smoke observer/source/data contract differs')
        rows=[json.loads(l) for l in (directory/'consumed.jsonl').read_text().splitlines() if l]
        if len(rows)<50:raise Review('smoke lacks 50 returned batches for updates0-49')
        counts={'base':0,'cf':0};motion={'push':0,'grasp':0}
        segments=read(cf/'segments.json');starts=[segment['lo'] for segment in segments]
        if not segments or starts[0]!=0 or segments[-1]['hi']!=82800 or any(a['hi']!=b['lo'] for a,b in zip(segments,segments[1:])):raise Review('frozen CF segments do not cover all frames')
        for i,row in enumerate(rows[:50]):
            indices=row['indices'];base=sum(index<549787 for index in indices)
            if row['batch_index']!=i or row['batch_size']!=len(indices) or any(type(index) is not int or index<0 or index>=round(549787/.75) for index in indices):raise Review('smoke returned-batch indices differ')
            if row['branch_counts']!={'base':base,'cf':len(indices)-base}:raise Review('smoke branch counts do not match actual sampler indices')
            if (sum(row['cf_kind_counts'].values())!=row['branch_counts']['cf'] or
                any(type(value) is not int or value<0 for value in row['motion_kind_counts'].values()) or
                sum(row['motion_kind_counts'].values())>row['branch_counts']['cf']):raise Review('smoke motion/CF kind counts are inconsistent')
            actual_kinds=Counter();actual_motion=Counter()
            for index in indices:
                if index<549787:continue
                frame=(index-549787)%82800;segment=segments[bisect_right(starts,frame)-1]
                kind=str(segment.get('kind','unknown'));variant=segment.get('variant');actual_kinds[kind]+=1
                if kind=='motion' or variant=='motion_true':actual_motion['push' if variant=='motion_alternative' else 'grasp' if variant=='motion_true' else str(variant or 'unknown')]+=1
            if Counter(row['cf_kind_counts'])!=actual_kinds or Counter(row['motion_kind_counts'])!=actual_motion:raise Review('observer motion counts differ from independently mapped frozen CF indices')
            for kind in counts:counts[kind]+=row['branch_counts'][kind]
            for kind in motion:motion[kind]+=row['motion_kind_counts'].get(kind,0)
        if min(counts.values())<1 or min(motion.values())<1:raise Review('first50 updated batches lack real base/CF/new motion push+grasp samples')
        timing={}
        if len(rows)>=51:
            durations=[(rows[i+1]['monotonic_ns']-rows[i]['monotonic_ns'])/1e9 for i in range(1,50)]
            timing=dict(observed_updates=49,mean_update_and_next_batch_s=sum(durations)/49,
                        min_s=min(durations),max_s=max(durations),excludes_initial_batch_and_initialization=True)
        return dict(updated_batches=50,branch_counts=counts,motion_kind_counts=motion,timing=timing,
                    observer_sha256=self.hash(directory/'observer.json'),consumed_sha256=self.hash(directory/'consumed.jsonl'))
    def child(self,name,argv,smoke=False):
        entry=self.state['jobs'].get(name);command=self.command(name,argv);job=HERE/'jobs'/name;log=Path(read(job/'command.json')['log'])
        if entry and entry['status'] in ('COMPLETE','FAILED'):return entry
        active=find_exact(command)
        if not active and not (job/'EXIT.json').exists():
            if entry:raise Review('prior attempt disappeared without exit receipt; no retry')
            self.state['jobs'][name]=entry=dict(status='LAUNCHING',command=command,log=str(log),started_utc=now(),started_epoch=time.time());self.write('LAUNCHING',active=name)
            with (job/'runner.log').open('x') as out:
                process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                  start_new_session=True,pass_fds=tuple(f.fileno() for f in self.locks),
                  env=dict(os.environ,OMP_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',JAX_PLATFORMS='cuda'))
            active=identity(process.pid)
            if not active:raise Review('runner exited before identity capture')
        entry=entry or dict(status='RUNNING',command=command,log=str(log));entry.update(status='RUNNING',identity=active);self.state['jobs'][name]=entry
        started=time.monotonic();peaks=entry.get('peak_memory_mib',[])
        try:
            while active and same(active):
                rows=metrics(log);self.write('SMOKE_RUNNING' if smoke else 'TRAINING_RUNNING',active=name,last_step=max(rows) if rows else None,loading_or_training=True)
                try:
                    memory=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=15).stdout.splitlines()
                    values=[int(value.strip()) for value in memory]
                    if len(values)==8:
                        peaks=values if not peaks else [max(a,b) for a,b in zip(peaks,values)]
                        entry['peak_memory_mib']=peaks;self.write('SMOKE_RUNNING' if smoke else 'TRAINING_RUNNING',active=name)
                except (ValueError,OSError,subprocess.SubprocessError):pass
                time.sleep(10)
            exit_value=read(job/'EXIT.json') if (job/'EXIT.json').exists() else None
            if not exit_value or exit_value['returncode']!=0:raise Review('trainer exited unsuccessfully or without receipt')
            if read(job/'STARTED.json')['argv']!=argv or exit_value.get('command_sha256')!=self.hash(job/'command.json'):raise Review('trainer exit receipt/command binding differs')
            rows=metrics(log)
            if not rows:raise Review('no real finite training metrics')
            if smoke:
                if set(rows)!=set(range(50)):raise Review('smoke must log all 50 real finite updates')
                entry['mixed_data_evidence']=self.smoke_evidence(job)
                if not peaks:raise Review('smoke has no measured eight-GPU memory samples')
            else:
                checkpoint=ROOT/'checkpoints/pi05_aloha_full_base'/name/'5000'
                if not (checkpoint/'_CHECKPOINT_METADATA').is_file() or not (checkpoint/'params').is_dir() or not (checkpoint/'assets').is_dir():raise Review('missing complete 5000-step checkpoint')
                files={str(p.relative_to(checkpoint)):dict(bytes=p.stat().st_size,sha256=self.hash(p)) for p in checkpoint.rglob('*') if p.is_file()}
                atomic(job/'CHECKPOINT_READY.json',dict(status='PASS',verified=True,checkpoint=str(checkpoint),files=files,release_sha256=self.hash(HERE/'RELEASE.json'),argv=argv))
            entry.update(status='COMPLETE',finished_utc=now(),last_metrics=rows[max(rows)],elapsed_s=time.time()-entry.get('started_epoch',time.time()),monitor_elapsed_s=time.monotonic()-started,peak_memory_mib=peaks,memory_sampling_interval_s=10)
        except (Review,ValueError,OSError) as error:
            entry.update(status='FAILED',finished_utc=now(),error=str(error))
            self.write('CHILD_FAILED',active=name)
            if active and same(active):stop_tree(active)
        self.write('CHILD_'+entry['status'],active=None);return entry
    def run(self):
        if socket.gethostname()!=EXPECTED_HOST:raise Review('training authorized only on exact H20-3 host')
        with (HERE/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    if self.adopt_active():continue
                    smoke=self.state['jobs'].get('motion_data_smoke_s42')
                    if smoke and smoke['status']=='FAILED':
                        for f in self.locks:f.close()
                        self.locks=[];self.write('BLOCKED_SMOKE_FAILED');time.sleep(60);continue
                    if all(self.state['jobs'].get(r['name'],{}).get('status') in ('COMPLETE','FAILED') for r in self.plan['recipes']):
                        for f in self.locks:f.close()
                        self.locks=[];self.write('COMPLETE_WITH_FAILURES' if any(v.get('status')=='FAILED' for v in self.state['jobs'].values()) else 'COMPLETE',active=None);time.sleep(60);continue
                    release_path=HERE/'RELEASE.json'
                    if not release_path.is_file():
                        self.write('WAIT_DATA')
                        base_path=Path(self.plan['gates']['base_data_ready']);self.finalize_base(base_path)
                        for key in ('base_data_ready','original_cf_ready','combined_cf_ready'):self.verified(self.plan['gates'][key])
                        if not self.evaluation_finished():raise Wait('old H20-3 evaluations not complete')
                        release=self.make_release()
                        atomic(release_path,release)
                    release=read(release_path);self.validate_release(release)
                    if not self.state.get('evaluation_retired'):self.retire_idle_evaluation()
                    if not self.reserve_gpus():raise Wait('all eight H20 compute slots must be idle')
                    if not smoke:
                        self.child('motion_data_smoke_s42',self.smoke_argv(),True);continue
                    self.state['smoke']=smoke
                    if smoke['status']!='COMPLETE':raise Review('smoke state is not verified COMPLETE')
                    for recipe in self.plan['recipes']:
                        if self.state['jobs'].get(recipe['name'],{}).get('status') in ('COMPLETE','FAILED'):continue
                        self.validate_release(release)
                        if not self.reserve_gpus():raise Wait('training slots not empty between jobs')
                        self.child(recipe['name'],recipe['argv']);break
                except Wait as error:self.write('WAIT_DATA_OR_RESOURCE',error=str(error));time.sleep(30)
                except (Review,ValueError,KeyError,OSError,subprocess.SubprocessError) as error:self.write('WAIT_REVIEW',error=str(error));time.sleep(60)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args(argv)
    plan=read(HERE/'plan.json')
    if not args.run:print(json.dumps(dict(status='PLAN_ONLY',training_started=False,plan=plan),indent=2));return 0
    if socket.gethostname()!=EXPECTED_HOST:raise Review('training authorized only on exact H20-3 host')
    Queue(plan).run()
if __name__=='__main__':main()
