"""Read-only verification of actual hist50 PID ownership; never sends signals."""
import json
import socket
import subprocess

import deadline as d


def main():
    host='a100-'+socket.gethostname().rsplit('-',1)[1]
    reports=[];errors=[]
    for name in d.scope()['jobs']:
        for run in sorted((d.W/'jobs'/name).glob('attempt*')):
            started=d.read(run/'STARTED.json')
            if started.get('host')!=host or (run/'EXIT.json').exists():continue
            try:
                tree=d.owned_tree(run,started)
                reports.append(dict(name=name,run=str(run),verified_tree=tree))
            except Exception as exc:errors.append(dict(name=name,error=repr(exc)))
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    gpu={int(s) for s in raw.splitlines() if s.strip().isdigit()}
    owned={r['pid'] for report in reports for r in report['verified_tree']}
    result=dict(status='PASS' if not errors else 'CHECK_REQUIRED',utc=d.utc(),host=host,
                active_jobs=len(reports),reports=reports,errors=errors,
                owned_gpu_pids=sorted(gpu&owned),unrelated_gpu_pids=sorted(gpu-owned),
                signals_sent=[],deadline_watcher=d.read(d.W/'deadline_20261111/nodes'/host/'CURRENT.json'))
    d.atomic(d.W/'deadline_20261111/nodes'/host/'OWNED_TREE_CHECK.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='reports'}))


if __name__=='__main__':main()
