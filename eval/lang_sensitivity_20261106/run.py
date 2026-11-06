import pathlib,os,socket,subprocess,fcntl,json,datetime
HERE=pathlib.Path(__file__).resolve().parent;E=HERE.parents[1];W=E/'validation/lang_sensitivity_20261106';W.mkdir(exist_ok=True,parents=True)
assert socket.gethostname()=='deepx-a100-40g-2'
handles=[]
for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(),E/'validation/a100_pool_20261104/locks'/socket.gethostname()]:
 root.mkdir(exist_ok=True,parents=True);f=(root/'gpu6.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
assert int(subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))<=256
assert not subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
for role in ['ctrl42','FM42','P','bn42','S']:
 out=W/role
 if (out/'RESULT.json').exists():continue
 out.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='6',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
 with (out/'probe.log').open('ab') as log:
  child=subprocess.Popen(['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(HERE/'probe.py'),'--role',role,'--out',str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=tuple(f.fileno() for f in handles))
 (W/'CURRENT.json').write_text(json.dumps(dict(role=role,pid=child.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
 code=child.wait();(out/'EXIT.json').write_text(json.dumps(dict(returncode=code))+'\n')
(W/'DONE_LOCAL.json').write_text(json.dumps(dict(roles=['ctrl42','FM42','P','bn42','S'],remote_pending=['bn43','C']))+'\n')
