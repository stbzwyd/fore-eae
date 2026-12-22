"""H20-3-only ordinary-vs-CFG evaluation of its completed local push s42.

No training or transfer. The ordinary E0 creates the expert cache; CFG E0 waits
for that full E0 and copies its expert scenes through the unchanged launcher.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import exploration_h20_queue_20261027 as base

ROOT=base.ROOT
HERE=ROOT/'validation/explore_cfg_h203_20261027'
EXP='motion_data_v2_push_s42'
CP=ROOT/'checkpoints/pi05_aloha_full_base'/EXP/'5000'
PLAIN_E0='e0_explore20261027_h203_pushs42_plain'
_old_build=base.build_command


def build_manifest():
    jobs=[]
    for service in ('plain','cfg'):
        for kind,priority in (('e0',0),('e1',1)):
            name=PLAIN_E0 if service=='plain' and kind=='e0' else (
                'e1_explore20261027_h203_pushs42_plain' if service=='plain' else 'explore_e5_cfg_h203_pushs42_'+kind)
            deps=[PLAIN_E0] if service=='cfg' and kind=='e0' else []
            job=base.pool.make_job(name,kind,CP,priority=priority,deps=deps,exp=EXP,service=service,
                guidance_scale=1.5,port_base=63800+20*len(jobs))
            job.update(gpus=4,min_gpus=1);jobs.append(job)
    plan=ROOT/'training/motion_training_20261026/plan.json'
    return dict(protocol='h203_local_push_cfg_control_v1',expected_host='dsw-256310-866b558db4-kvnfm',jobs=jobs,
        local_training_receipt=str(ROOT/'training/motion_training_20261026/jobs'/EXP/'CHECKPOINT_READY.json'),
        source_plans={str(plan):base.pool.sha(plan)},training=False,transfer=False)


def checkpoint_ready(job):
    receipt=ROOT/'training/motion_training_20261026/jobs'/EXP/'CHECKPOINT_READY.json'
    if not receipt.is_file() or not CP.is_dir():return False
    value=base.pool.read(receipt)
    state=base.pool.read(ROOT/'training/motion_training_20261026/state.json') or {}
    if (value.get('status')!='PASS' or value.get('verified') is not True or
        value.get('checkpoint')!=str(CP) or state.get('jobs',{}).get(EXP,{}).get('status')!='COMPLETE'):
        raise base.pool.old.Review('Local training/checkpoint is not verified COMPLETE')
    files={k:v for k,v in value.get('files',{}).items() if k.startswith(('params/','assets/'))}
    actual={str(p.relative_to(CP)) for directory in ('params','assets') for p in (CP/directory).rglob('*') if p.is_file()}
    if not files or set(files)!=actual or not any(k.startswith('assets/') for k in files):
        raise base.pool.old.Review('Local checkpoint params/assets inventory differs')
    cache=HERE/'local_checkpoint_verified.json';receipt_sha=base.pool.sha(receipt)
    cached=base.pool.read(cache)
    if cached:
        if cached.get('receipt_sha256')!=receipt_sha:raise base.pool.old.Review('Local training receipt changed')
        for name,stat in cached['stat_identity'].items():
            s=Path(name).stat()
            if [s.st_size,s.st_mtime_ns]!=stat:raise base.pool.old.Review('Local verified checkpoint changed')
        return True
    stats={};last=0
    for name,item in files.items():
        p=CP/name
        if Path(name).is_absolute() or '..' in Path(name).parts:raise base.pool.old.Review('Unsafe checkpoint relative path')
        before=p.stat()
        if before.st_size!=item['bytes']:raise base.pool.old.Review('Local checkpoint size differs')
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):
                h.update(chunk)
                if time.monotonic()-last>5:
                    base.pool.atomic(HERE/'heartbeat.json',dict(heartbeat_utc=base.pool.now(),pid=os.getpid(),phase='VERIFY_LOCAL_CHECKPOINT',file=name));last=time.monotonic()
        after=p.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or h.hexdigest()!=item['sha256']:
            raise base.pool.old.Review('Local checkpoint full SHA differs')
        stats[str(p)]=[after.st_size,after.st_mtime_ns]
    base.pool.atomic(cache,dict(status='PASS',verified=True,checkpoint=str(CP),receipt_sha256=receipt_sha,
        stat_identity=stats,files_verified=len(stats),optimizer_read=False,created_utc=base.pool.now()))
    return True


def build_command(job,assigned,attempt):
    command,env,output=_old_build(job,assigned,attempt)
    if job['kind']=='e0':
        position=command.index('--expert-source')
        if job['service']=='plain':del command[position:position+2]
        else:command[position+1]=str(ROOT/'eval/results'/PLAIN_E0)
    return command,env,output


class H203Pool(base.ExplicitPool):
    def nodes(self):
        rows=base.physical_gpus()
        for row in rows:row['idle']=row['idle'] and base.lock_available(row['index'])
        return {'h20_3':dict(eligible=True,gpus=rows,transport={'kind':'local'},host=socket.gethostname())}
    def retire_held_controller(self):
        pass  # The old H203 training queue completed and owns no active GPU job.
    def launch(self,job,slot,nodes):
        state=self.state(job['name']);attempt=state.get('retries',0)
        log=HERE/'logs'/f'{job["name"]}.a{attempt}.log';log.parent.mkdir(parents=True,exist_ok=True)
        assignment=dict(state,job=job,name=job['name'],status='starting',node=slot['node'],gpus=slot['gpus'],
            launch_epoch=time.time(),started_utc=base.pool.now(),updated_utc=base.pool.now(),log=str(log),retries=attempt)
        path=HERE/'assignments'/f'{job["name"]}.a{attempt}.json'
        if path.exists():raise base.pool.old.Review('Immutable H203 attempt already exists')
        base.pool.atomic(path,assignment);base.pool.atomic(base.pool.state_path(job['name']),assignment)
        command=[base.pool.JAX,'-u',str(Path(__file__).resolve()),'--worker',str(path)]
        with path.with_suffix('.worker.log').open('x') as out:
            child=subprocess.Popen(command,cwd=ROOT/'eval',stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        value=base.pool.identity(child.pid)
        base.pool.atomic(path.with_suffix('.launch.json'),dict(worker_pid=child.pid,worker_start_ticks=value['start_ticks'],worker_uid=value['uid'],worker_argv=command))


base.HERE=HERE
base.build_manifest=build_manifest
base.checkpoint_ready=checkpoint_ready
base.build_command=build_command
base.ExplicitPool=H203Pool

if __name__=='__main__':base.main()
