"""Apply the explicit CFG stop decision through queue configuration, then SIGTERM.

No broad process names/groups are signalled. All raw results and prior registries
are retained. The native EAE launcher handles cleanup; exact descendants are a
fallback only if its cleanup does not finish.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import time

ROOT = Path(__file__).resolve().parents[2]
MARKER = 'claude-cfg-stop-20261101'
STATUS = 'STOPPED_BY_DECISION_20261101'
A100 = {f'a100fx_20261031_e0_fm{s}cfg15_r{rep}' for s in (42, 43) for rep in (0, 1)}
H20 = {'h20cfg_20261031_drop42_plain_e1_r0'} | {
    f'h20cfg_20261031_drop42_cfg{scale}_{kind}_r0'
    for scale in (125, 150, 200) for kind in ('e0', 'e1')}

def read(p):
    return json.loads(p.read_text())

def atomic(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    q.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    q.replace(p)

def ident(pid):
    try:
        p = Path('/proc') / str(pid)
        s = (p/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, ppid=int(s[1]), ticks=int(s[19]), state=s[0],
                    uid=p.stat().st_uid,
                    argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v])
    except (FileNotFoundError, ProcessLookupError):
        return None

def same(v):
    w = ident(v['pid'])
    return w and w['state'] != 'Z' and all(w[k] == v[k] for k in ('ticks', 'uid', 'argv'))

def processes():
    return [v for p in Path('/proc').glob('[0-9]*')
            if (v := ident(int(p.name))) and v['uid'] == os.getuid() and v['state'] != 'Z']

def signal_exact(v, sig):
    if same(v):
        os.kill(v['pid'], sig)

def main(machine, apply):
    host = socket.gethostname()
    assert host == {'a100':'deepx-a100-40g-3', 'h20':'dsw-256313-7c5577578f-l44qk'}[machine], host
    # The local decision is copied to H20 as an exact, separately archived receipt.
    decision = ROOT/'docs/G4_PROGRESS.md' if machine == 'a100' else Path(__file__).with_name('DECISION.md')
    assert MARKER in decision.read_text()
    d = ROOT/'eval'/('a100_eval_20261030' if machine == 'a100' else 'cfg_scan_20261031')
    names = A100 if machine == 'a100' else H20
    state = read(d/'runtime/state.json')
    pointer = read(d/'QUEUE_REVISION_CURRENT.json') if machine == 'a100' else None
    registry = read(Path(pointer['registry'])) if pointer else read(d/'REGISTRY.json')
    assert names <= {j['name'] for j in registry['jobs']}
    jobs = [j for j in registry['jobs'] if j['name'] in names]
    procs = processes()
    targets = []
    for j in jobs:
        rec = state['jobs'].get(j['name'], {})
        folders = list((d/'runtime/attempts'/j['name']).glob('attempt*'))
        roots = [v for v in procs if any(str(f/'job.json') in v['argv'] for f in folders)
                 and any(str(d/n) in v['argv'] for n in ('launch_r3.py', 'launch_h204_r2.py', 'launch_h204.py'))]
        family = {v['pid']:v for v in roots}
        while True:
            added = [v for v in procs if v['ppid'] in family and v['pid'] not in family]
            if not added:break
            family.update({v['pid']:v for v in added})
        targets.append(dict(job=j, previous_state=rec, launchers=roots,
                            descendants=list(family.values()), folders=[str(f) for f in folders]))
    print(json.dumps(dict(machine=machine, mode='apply' if apply else 'plan', targets=[
        dict(name=t['job']['name'], launchers=[v['pid'] for v in t['launchers']],
             processes=len(t['descendants']), status=t['previous_state'].get('status')) for t in targets])), flush=True)
    if not apply:return
    receipt_dir = ROOT/'validation/cfg_stop_20261101'/f'{machine}_{time.time_ns()}'
    receipt_dir.mkdir(parents=True)
    atomic(receipt_dir/'BEFORE.json', dict(registry=registry, pointer=pointer, state=state, targets=targets))
    if machine == 'a100':
        with (d/'queue_revision.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert read(d/'QUEUE_REVISION_CURRENT.json') == pointer, 'Concurrent queue revision'
            for j in registry['jobs']:
                if j['name'] in names:j.update(queue_disabled=True, decision_status=STATUS, decision=MARKER)
            revised = d/f'queue_revision_cfg_stop_{time.time_ns()}.json'
            atomic(revised, registry)
            atomic(d/'QUEUE_REVISION_CURRENT.json', dict(registry=str(revised),
                sha256=hashlib.sha256(revised.read_bytes()).hexdigest(), reason=MARKER))
    else:
        # Stop the phase2-admission guardian first, so it cannot regenerate work.
        # CPU reports already written are retained; remaining classification is offline.
        controllers = [v for v in processes() if str(d/'report_keeper.py') in v['argv']]
        reporters = [v for v in processes() if str(d/'report_select.py') in v['argv']]
        atomic(receipt_dir/'REPORT_ADMISSION_BEFORE.json', dict(keepers=controllers, reporters=reporters))
        for v in controllers:signal_exact(v, signal.SIGTERM)
        for v in reporters:signal_exact(v, signal.SIGTERM)
        deadline = time.monotonic()+10
        while any(same(v) for v in controllers+reporters) and time.monotonic()<deadline:time.sleep(.25)
        assert not any(same(v) for v in controllers+reporters), 'Phase2 producer still live'
        p2 = read(d/'PHASE2_READY.json')
        extra = read(Path(p2['registry']))
        atomic(receipt_dir/'PHASE2_BEFORE.json', dict(pointer=p2, registry=extra))
        keep = 'h20cfg_20261031_fm42_plain_e0_r1'
        removed = [j for j in extra['jobs'] if j['name'] != keep]
        # The approved removal applies to queued expansion. Unexpected live jobs
        # are not silently killed by this generic filter.
        assert all(state['jobs'].get(j['name'], {}).get('status') not in ('RUNNING',) for j in removed)
        extra['jobs'] = [j for j in extra['jobs'] if j['name'] == keep]
        newp = receipt_dir/'PHASE2_RETAINED.json'
        atomic(newp, extra)
        atomic(receipt_dir/'PHASE2_CANCELLED_PENDING.json', removed)
        atomic(d/'PHASE2_READY.json', dict(registry=str(newp),sha256=hashlib.sha256(newp.read_bytes()).hexdigest(),
            selection_complete=True, reason='CFG queue closed by '+MARKER+'; not scientific promotion'))
        registry['jobs'] = [j for j in registry['jobs'] if j['name'] not in names]
        registry.setdefault('cancelled_jobs', []).extend(dict(j, decision_status=STATUS, decision=MARKER) for j in jobs)
        atomic(d/'REGISTRY.json', registry)
    atomic(receipt_dir/'ADMISSION_CLOSED.json', dict(status=STATUS, names=sorted(names), marker=MARKER))
    # Let the unchanged native EAE launcher run its own finally-cleanup and let
    # the durable runner record its real interrupted exit code.
    for target in targets:
        for v in target['launchers']:signal_exact(v, signal.SIGTERM)
    deadline = time.monotonic()+40
    while any(same(v) for t in targets for v in t['descendants']) and time.monotonic()<deadline:time.sleep(1)
    survivors = [v for t in targets for v in t['descendants'] if same(v)]
    atomic(receipt_dir/'CLEANUP_REMAINDERS.json', survivors)
    for v in survivors:signal_exact(v, signal.SIGTERM)
    deadline = time.monotonic()+5
    while any(same(v) for v in survivors) and time.monotonic()<deadline:time.sleep(.25)
    for v in survivors:signal_exact(v, signal.SIGKILL)
    rows=[]
    for target in targets:
        j=target['job'];out=Path(j['out']);raw=[]
        for p in sorted(out.glob('*/episode*/result.json')):
            v=read(p);raw.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                complete=bool(v.get('complete')),skipped=bool(v.get('skipped'))))
        row=dict(name=j['name'],status=STATUS,decision=MARKER,kind=j['kind'],
            expected=len(j['tasks'])*len(j['episodes']),completed=sum(v['complete'] and not v['skipped'] for v in raw),
            result_files=raw,out=str(out),previous_state=target['previous_state'],
            survivors=[v for v in target['descendants'] if same(v)])
        assert not row['survivors'], 'Exact target process survived'
        atomic(receipt_dir/(j['name']+'.json'),row);rows.append(row)
        for folder in target['folders']:
            p=Path(folder)/(STATUS+'.json')
            if not p.exists():atomic(p,dict(status=STATUS,receipt=str(receipt_dir/(j['name']+'.json'))))
    final=dict(status='STOPPED',machine=machine,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        receipt_dir=str(receipt_dir),jobs=rows)
    atomic(receipt_dir/'RESULT.json',final)
    print(json.dumps(dict(status='STOPPED',receipt_dir=str(receipt_dir),jobs=[
        {k:r[k] for k in ('name','completed','expected')} for r in rows])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--machine',choices=['a100','h20'],required=True)
    p.add_argument('--apply',action='store_true');a=p.parse_args();main(a.machine,a.apply)
