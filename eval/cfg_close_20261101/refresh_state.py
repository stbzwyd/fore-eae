"""Reload the existing controller with durable cancelled-job state; keep workers."""
import argparse
import json
from pathlib import Path
import signal
import time
from stop import ROOT, STATUS, A100, H20, read, atomic, ident, same, signal_exact

def main(machine):
    d=ROOT/'eval'/('a100_eval_20261030' if machine=='a100' else 'cfg_scan_20261031')
    names=A100 if machine=='a100' else H20
    keeper=read(d/'runtime'/('keeper_r5.json' if machine=='a100' else 'keeper.json'))
    parent=ident(keeper['pid']);child=keeper['processes']['controller'] if machine=='a100' else keeper['controller']
    assert parent and str(d/('keeper_r5.py' if machine=='a100' else 'controller_r2.py')) in parent['argv']
    if machine=='h20':assert '--supervise' in parent['argv']
    assert child and same(child)
    receipts={}
    for p in sorted((ROOT/'validation/cfg_stop_20261101').glob(machine+'_*/RESULT.json')):
        for row in read(p)['jobs']:receipts[row['name']]=dict(receipt=str(p),row=row)
    assert names<=set(receipts)
    state_path=d/'runtime/state.json'
    archive=ROOT/'validation/cfg_stop_20261101'/f'{machine}_state_reload_{time.time_ns()}.json'
    before=read(state_path)
    signal_exact(parent,signal.SIGSTOP)
    try:
        signal_exact(child,signal.SIGTERM)
        end=time.monotonic()+10
        while same(child) and time.monotonic()<end:time.sleep(.1)
        assert not same(child),'Controller did not exit; no state overwrite'
        current=read(state_path)
        for name in names:
            current['jobs'][name].update(status=STATUS,decision_receipt=receipts[name]['receipt'],
                completed_scenes=receipts[name]['row']['completed'],runner=None)
        atomic(state_path,current)
        atomic(archive,dict(before=before,keeper=parent,old_controller=child,cancelled=sorted(names)))
    finally:signal_exact(parent,signal.SIGCONT)
    end=time.monotonic()+30
    while time.monotonic()<end:
        time.sleep(1);s=read(state_path)
        if s['pid']!=child['pid'] and all(s['jobs'][n]['status']==STATUS for n in names):
            print(json.dumps(dict(status='PASS',machine=machine,new_controller=s['pid'],cancelled=len(names),receipt=str(archive))))
            return
    raise RuntimeError('Controller restart not observed; original keeper resumed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--machine',choices=['a100','h20'],required=True);main(p.parse_args().machine)
