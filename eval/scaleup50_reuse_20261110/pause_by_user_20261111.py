"""Pause only registered historical execute50 work, preserving every result."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import time
import deadline as d

MARKER='claude-pause-scaleup50-exec50-20261111'
OUT=d.W/'pause_20261111'

def matching_cpu():
    rows=[]
    targets={str(d.H/'controller.py'),str(d.H/'deadline.py')}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            row=d.identity(int(p.name))
            if row['uid']==os.getuid() and targets.intersection(row['argv']) and any(f in row['argv'] for f in ['--run','--supervise','--watch']):rows.append(row)
        except (OSError,ValueError,IndexError):pass
    return sorted(rows,key=lambda r:'--supervise' not in r['argv'])

def register_pause():
    assert d.paused()
    jobs=d.read(d.W/'MANIFEST.json')['jobs']
    records=[]
    for j in jobs:
        directory=d.W/'jobs'/j['name']; directory.mkdir(exist_ok=True,parents=True)
        term=directory/'TERMINAL.json'; old=d.read(term); snapshot=d.result_snapshot(d.scope()['jobs'][j['name']])
        if snapshot['complete'] or old.get('status')=='COMPLETE':
            records.append(dict(name=j['name'],status='COMPLETE_RETAINED',snapshot=snapshot));continue
        receipt=OUT/'prior_terminals'/(j['name']+'.json');receipt.parent.mkdir(exist_ok=True)
        if not receipt.exists():d.atomic(receipt,dict(terminal_existed=term.exists(),value=old))
        new=dict(status='PAUSED_BY_USER',utc=d.utc(),source_marker=MARKER,name=j['name'],scientific_failure=False,retry_allowed=False,partial_results_retained=True,previous_status=old.get('status'),snapshot=snapshot)
        d.atomic(term,new);records.append(new)
    report=dict(utc=d.utc(),source_marker=MARKER,status='PAUSED_BY_USER',jobs=records)
    d.atomic(OUT/'REGISTERED_PAUSES.json',report)
    print(json.dumps(dict(status='PAUSES_REGISTERED',complete=sum(r['status']=='COMPLETE_RETAINED' for r in records),paused=sum(r['status']=='PAUSED_BY_USER' for r in records))))

def stop_local():
    assert d.paused()
    host='a100-'+socket.gethostname().rsplit('-',1)[1];assert host in ['a100-1','a100-2','a100-3']
    out=OUT/'nodes'/host;out.mkdir(parents=True,exist_ok=True)
    cpu=matching_cpu();errors=[];stops=[]
    for row in cpu:d.signal_exact(row,signal.SIGTERM)
    for j in d.read(d.W/'MANIFEST.json')['jobs']:
        for run in sorted((d.W/'jobs'/j['name']).glob('attempt*')):
            started=d.read(run/'STARTED.json')
            if started.get('host')!=host or (run/'EXIT.json').exists():continue
            try:
                stop=d.stop_run(run,started);stops.append(dict(name=j['name'],run=str(run),**stop))
            except (OSError,AssertionError,ValueError,KeyError) as ex:errors.append(dict(name=j['name'],run=str(run),error=repr(ex)))
    d.atomic(out/'STOP_REQUESTED.json',dict(utc=d.utc(),host=host,source_marker=MARKER,cpu=cpu,stops=stops,errors=errors))
    until=time.monotonic()+40
    while time.monotonic()<until and any(d.same_process(r) for r in cpu+[r for s in stops for r in s.get('verified_tree',[])]):time.sleep(.25)
    for r in cpu:
        if d.same_process(r):d.signal_exact(r,signal.SIGKILL)
    for s in stops:
        for r in reversed(s.get('verified_tree',[])):
            if d.signal_exact(r,signal.SIGKILL):s['signalled'].append(dict(pid=r['pid'],signal='SIGKILL'))
    time.sleep(1)
    for s in stops:
        s['remaining']=[r for r in s.get('verified_tree',[]) if d.same_process(r)]
        s['status']='OWNED_TREE_STOPPED' if not s['remaining'] else 'STOP_INCOMPLETE'
        d.atomic(Path(s['run'])/'USER_PAUSE.json',dict(utc=d.utc(),source_marker=MARKER,**s))
    remaining=matching_cpu()
    rows=[d.result_snapshot(d.scope()['jobs'][j['name']]) for j in d.read(d.W/'MANIFEST.json')['jobs']]
    totals={m:dict(episodes=sum(r['episodes'] for r in rows if r['model']==m),successes=sum(r['successes'] for r in rows if r['model']==m),complete_tasks=sum(r['complete'] for r in rows if r['model']==m)) for m in ['expanded_plain','expanded_bn']}
    final=dict(utc=d.utc(),host=host,source_marker=MARKER,status='PAUSED_BY_USER',cpu_stopped=cpu,cpu_remaining=remaining,stops=stops,errors=errors,totals=totals)
    d.atomic(out/'STOPPED.json',final)
    d.atomic(d.W/'nodes'/host/'CURRENT.json',dict(utc=d.utc(),host=host,phase='PAUSED_BY_USER',source_marker=MARKER,jobs={j['name']:d.read(d.W/'jobs'/j['name']/'TERMINAL.json') for j in d.read(d.W/'MANIFEST.json')['jobs']}))
    print(json.dumps(dict(host=host,cpu_stopped=[r['pid'] for r in cpu],jobs_stopped=[dict(name=s['name'],pids=[r['pid'] for r in s.get('verified_tree',[])],remaining=[r['pid'] for r in s['remaining']]) for s in stops],errors=errors,cpu_remaining=[r['pid'] for r in remaining],totals=totals)))
    if errors or remaining or any(s['remaining'] for s in stops):raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--stop-local',action='store_true');a=p.parse_args()
    register_pause() if a.register else stop_local()
