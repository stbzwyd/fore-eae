from pathlib import Path
import base64,json,subprocess,shlex,zlib,datetime
E=Path(__file__).resolve().parents[2]
D=Path(__file__).resolve().parent
files={str(p.relative_to(E)):base64.b64encode(p.read_bytes()).decode() for p in [E/'training/small_pilots_20261105'/n for n in ['external_assignment.py','h20_queue.py','h20_eval.py']]}
script='''from pathlib import Path
import json,base64,zlib,sys,os,fcntl,signal,subprocess,time,datetime,socket
os.umask(0)
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
L=Path('/home/yandong.wang/a100root')/str(E).lstrip('/')
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=S/'training/small_pilots_20261105/runtime_h20'
files=json.loads(zlib.decompress(sys.stdin.buffer.read()));host=sys.argv[1]
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2)+'\\n');t.replace(p)
def identity(pid):
 try:
  p=Path('/proc',str(pid));s=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
  if s[0]=='Z':return None
  return {'pid':pid,'start_ticks':int(s[19]),'argv':p.joinpath('cmdline').read_bytes().decode().split('\\0')[:-1]}
 except OSError:return None
claim=(W/'claims/p.lock').open('a');fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
if read(W/'arms/p/OWNER.json') or list((W/'arms/p/jobs').glob('*/STARTED.json')):
 raise RuntimeError('P has a real training owner/start; do not migrate or signal')
for rel,encoded in files.items():
 if host!='h20-4':continue
 b=base64.b64decode(encoded)
 for root in [E,L]:
  p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.external.tmp');t.write_bytes(b);t.replace(p)
assignment={'status':'ASSIGNED_EXTERNAL','arm':'p','assigned_host':'a100-3','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reason':'User authorizes A100 training; existing A100 data and idle GPUs are available','source_training_name':'sep2x2_20261105_plain_s42','external_result_path':str(W/'external_results/p.json'),'not_a_training_result':True}
p=W/'external_assignments/p.json'
old=read(p)
if old and old.get('assigned_host')!='a100-3':raise RuntimeError('Conflicting external assignment')
if not old:atomic(p,assignment)
stopped=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:
  if proc.stat().st_uid!=os.getuid():continue
 except OSError:continue
 who=identity(int(proc.name))
 if not who:continue
 scripts=[x for x in who['argv'] if x in [str(E/'training/small_pilots_20261105/h20_queue.py'),str(L/'training/small_pilots_20261105/h20_queue.py')]]
 if host=='h20-4':scripts += [x for x in who['argv'] if x in [str(E/'training/small_pilots_20261105/h20_eval.py'),str(L/'training/small_pilots_20261105/h20_eval.py')]]
 if scripts and 'python' in Path(who['argv'][0]).name:stopped.append(who)
# Supervisors first, then plain CPU controllers; none of these commands are GPU runners.
stopped.sort(key=lambda x:('--supervise' not in x['argv'],x['pid']))
for who in stopped:
 if identity(who['pid'])==who:os.kill(who['pid'],signal.SIGTERM)
for _ in range(50):
 if not any(identity(x['pid'])==x for x in stopped):break
 time.sleep(.1)
if any(identity(x['pid'])==x for x in stopped):raise RuntimeError('CPU waiters did not stop')
claim.close()
node=W/'nodes'/host;node.mkdir(parents=True,exist_ok=True)
started=[]
for basename,args in [('h20_queue.py',['--supervise'])]+([('h20_eval.py',['--supervise'])] if host=='h20-4' else []):
 log=node/(basename+'.external_'+str(time.time_ns())+'.log')
 with log.open('x') as f:child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(E/'training/small_pilots_20261105'/basename),*args],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 started.append({'pid':child.pid,'script':basename,'identity':identity(child.pid),'log':str(log)})
time.sleep(2)
proof={'status':'EXTERNAL_P_ASSIGNED_AND_CPU_RELOADED','host':host,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'assignment':read(p),'stopped_cpu':stopped,'started_cpu':started,'node_current':read(node/'CURRENT.json'),'gpu_processes_signalled':False}
atomic(W/'external_assignments'/('DEPLOY_'+host+'.json'),proof)
print(json.dumps(proof))
'''
packed=zlib.compress(json.dumps(files).encode(),9)
records=json.loads((D/'EXTERNAL_ASSIGNMENT_DEPLOYED.json').read_text())
for host in ['h20-1','h20-2','h20-3']:
 r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote',host,'--purpose','deploy','--command',shlex.join(['/usr/bin/python3','-B','-c',script,host])],input=packed,capture_output=True,timeout=90)
 (D/('EXTERNAL_ASSIGNMENT_'+host+'.stderr')).write_bytes(r.stderr)
 if r.returncode:raise RuntimeError((r.stdout+r.stderr).decode(errors='replace'))
 records[host]=json.loads(r.stdout);(D/'EXTERNAL_ASSIGNMENT_DEPLOYED.json').write_text(json.dumps(records,indent=2)+'\n')
 print(json.dumps({'host':host,'status':records[host]['status'],'node':records[host]['node_current'].get('phase')}),flush=True)
