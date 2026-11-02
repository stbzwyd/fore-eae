"""Finite existing-pipe handoff for the approved two-update H20 diagnosis."""
from pathlib import Path
import datetime,fcntl,json,os,shlex,subprocess,time,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
CLI=Path.home()/'.local/bin/fore-remote'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,v):
    temp=path.with_name(path.name+'.pending');temp.write_text(json.dumps(v,indent=2)+'\n');temp.replace(path)
def state(phase,**kwargs):atomic(HERE/'CHAIN_STATE.json',dict(phase=phase,utc=now(),owner_pid=os.getpid(),**kwargs))
def progress(message):
    with (ROOT/'validation/g4_weekend_monitor/progress.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
        with (ROOT/'docs/G4_PROGRESS.md').open('a') as f:f.write(f'\n\n### {stamp} 北京：CRAFT 单卡 NaN 独立诊断\n\n{message}\n')
def rpc(code,purpose='status'):
    command=shlex.join(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-c',code])
    p=subprocess.run([str(CLI),'h20-3','--purpose',purpose,'--command',command],capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError('Existing authenticated pipe failed; no re-login: '+p.stderr.decode(errors='replace')[-800:])
    return json.loads(p.stdout)

def main():
    with (HERE/'chain.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        end=time.monotonic()+3600
        while not (HERE.parent/'BATCH_EXPORT.json').exists():
            if time.monotonic()>end:raise TimeoutError('CPU batch export deadline')
            state('WAIT_BATCH_EXPORT');time.sleep(20)
        state('TRANSFER_SMALL_BATCHES')
        transfer=subprocess.run(['/usr/bin/python3','-B',str(HERE.parent/'deploy_probe.py'),'batches'],capture_output=True,text=True,timeout=900)
        atomic(HERE/'CHAIN_TRANSFER.json',dict(utc=now(),returncode=transfer.returncode,stdout=transfer.stdout,stderr=transfer.stderr))
        if transfer.returncode:raise RuntimeError('Small batch transfer failed, retained evidence')
        code=f'''from pathlib import Path
import json,subprocess,fcntl,os
D=Path({str(HERE)!r})
with (D/'remote_launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 p=D/'REMOTE_LAUNCH.json'
 if p.exists():print(p.read_text())
 else:
  with (D/'RUNNER_LAUNCH.log').open('x') as out:
   c=subprocess.Popen(['/usr/bin/python3','-u','-B',str(D/'runner.py')],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  value=dict(pid=c.pid,start_ticks=int(Path('/proc',str(c.pid),'stat').read_text().rsplit(')',1)[1].split()[19]))
  p.write_text(json.dumps(value)+'\\n');print(json.dumps(value))
'''
        launched=rpc(code,'deploy');atomic(HERE/'REMOTE_LAUNCH_RECEIPT.json',dict(utc=now(),**launched))
        progress('H20-3 GPU0 的独立完整3B、最多2步CPU优化器复现已派发；先经空卡/锁核验，再加载B0。只传同配方捕获的2批真实样本；上游default_rng未固定，不能称历史精确重放。不补大数据。此诊断不阻挡A100 8卡试跑；尚无根因定位。')
        deadline=time.monotonic()+7800
        while time.monotonic()<deadline:
            code=f'''from pathlib import Path
import json
D=Path({str(HERE)!r}); out={{}}
for name in ['H20_STARTED.json','H20_HEARTBEAT.json','H20_TERMINAL.json','H20_REPLAY_RESULT.json','H20_REPLAY_FAILED.json']:
 p=D/name
 if p.exists():out[name]=json.loads(p.read_text())
p=D/'REMOTE_LAUNCH.json';launch=json.loads(p.read_text());proc=Path('/proc',str(launch['pid']))
out['runner_alive']=proc.exists() and int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])==launch['start_ticks'] and (proc/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
out['updates']=[p.name for p in (D/'updates').glob('UPDATE_*.json')]
print(json.dumps(out))
'''
            snapshot=rpc(code);atomic(HERE/'H20_STATUS_MIRROR.json',dict(utc=now(),snapshot=snapshot))
            if snapshot.get('H20_TERMINAL.json') or not snapshot['runner_alive']:
                detail=rpc(f'''from pathlib import Path
import json
D=Path({str(HERE)!r});out={{}}
for p in (D/'updates').glob('UPDATE_*.json'):out[p.name]=json.loads(p.read_text())
out['runner_log']=(D/'RUNNER_LAUNCH.log').read_text(errors='replace')[-4000:]
p=D/'H20_REPLAY_attempt1.log';out['replay_log_tail']=p.read_bytes().replace(b'\\0',b'').decode(errors='replace')[-6000:] if p.exists() else ''
print(json.dumps(out))
''')
                atomic(HERE/'H20_UPDATE_EVIDENCE.json',detail)
                terminal=dict(utc=now(),status='COMPLETE' if snapshot.get('H20_TERMINAL.json',{}).get('returncode')==0 else 'NEEDS_ATTENTION',snapshot=snapshot)
                atomic(HERE/'CHAIN_TERMINAL.json',terminal);state(terminal['status'])
                failures=[dict(update=k,kind=v.get('failure_kind'),bad=[dict(phase=phase,group=g,**r) for phase in ['pre','post'] for g,rows in v.get(phase,{}).items() for r in rows if not r['finite']][:3]) for k,v in detail.items() if k.startswith('UPDATE_') and v.get('failure_kind')!='FINITE']
                progress('独立H20单卡诊断 '+terminal['status']+'。逐叶/metric-only结果：`'+json.dumps(failures,ensure_ascii=False)+'`。收据 `training/craft_20261102_nan_diagnosis/attempt2/CHAIN_TERMINAL.json` 和 `H20_UPDATE_EVIDENCE.json`；小模型CPU通过不冒充原故障复现。')
                return
            state('H20_DIAG_RUNNING',runner=launched,updates=snapshot['updates']);time.sleep(60)
        raise TimeoutError('H20 diagnostic watchdog deadline')

if __name__=='__main__':
    try:main()
    except BaseException:
        error=traceback.format_exc();atomic(HERE/'CHAIN_FAILED.json',dict(status='NEEDS_ATTENTION',utc=now(),error=error));state('NEEDS_ATTENTION',error=error)
        progress('NEEDS_ATTENTION：独立单卡NaN诊断停止；A100正式队列不受其阻挡。'+error[-1600:])
        raise
