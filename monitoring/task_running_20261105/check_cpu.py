"""Current-only filtering, source freshness and score omission; no GPU/network."""
import datetime as dt
import importlib.util
import json
import tempfile
from pathlib import Path
import dashboard as d

now = dt.datetime.fromisoformat('2026-11-05T03:00:00+00:00').timestamp()
def job(name, complete=False, alive=True):
    return dict(name=name,status='RUNNING',gpu=1,runner_alive=alive,started_utc='2026-11-05T01:00:00+00:00',
                kind='e0',progress=dict(complete=complete,episodes=20,expected=80,success_rate=.987654))
sample = dict(native={'h20-4':dict(observed_utc='2026-11-05T03:00:00+00:00',
    jobs=[job('LIVE_ONLY'),job('OLD_COMPLETE',True),job('DEAD_UNCERTAIN',alive=False)])},fleet={},queues={},downloads={})
text=d.render(sample,now)
main=text.split('## 正在运行的实验')[1].split('## 待读取确认')[0]
assert 'LIVE_ONLY' in main and 'DEAD_UNCERTAIN' not in main and 'OLD_COMPLETE' not in text
assert '0.987654' not in text and 'success_rate' not in text
sample['native']['h20-4']['connection_error']='channel unavailable'
text=d.render(sample,now)
main=text.split('## 正在运行的实验')[1].split('## 待读取确认')[0]
assert 'LIVE_ONLY' not in main and '不能确认任务仍在运行' in text
sample['native']['h20-4'].pop('connection_error')
sample['native']['h20-4']['observed_utc']='2026-11-05T02:00:00+00:00'
text=d.render(sample,now)
main=text.split('## 正在运行的实验')[1].split('## 待读取确认')[0]
assert 'LIVE_ONLY' not in main
assert '端点' in d.purpose('ainterp_20261031_e0_i1e4w01_r0')
sample['queues']={'ADOPTED_TEST':dict(phase='ADOPTING_TRAIN', verified_child_alive=True,
    source=str(d.HERE/'test_fixture/CURRENT.json'),job='train',utc='2026-11-05T03:00:00+00:00')}
text=d.render(sample,now)
main=text.split('## 正在运行的实验')[1].split('## 待读取确认')[0]
assert 'ADOPTED_TEST' in main
sample['queues']['ADOPTED_TEST']['verified_child_alive']=False
text=d.render(sample,now)
main=text.split('## 正在运行的实验')[1].split('## 待读取确认')[0]
assert 'ADOPTED_TEST' not in main and '训练子进程未核实' in text
sample['queues']={}
text=d.render(sample,now)
assert 'a100-1、a100-2 的采集状态待确认' in text and '数据采集使用 0 张GPU' not in text
sample['fleet']={'hosts':{'a100-2':dict(status='OK',utc='2026-11-05T03:00:00+00:00',
    current={'active_jobs':{str(i):{'utc':'2026-11-05T02:00:00+00:00'} for i in range(8)}})}}
text=d.render(sample,now)
assert '数据采集已确认 8 张GPU；a100-1 的采集状态待确认' in text
sample['fleet']['hosts']['a100-1']=dict(status='OK',utc='2026-11-05T03:00:00+00:00',current={'active_jobs':{}})
sample['fleet']['hosts']['a100-2']['current']['active_jobs']={}
text=d.render(sample,now)
assert '数据采集使用 0 张GPU' in text and '采集状态待确认' not in text
cfg='a100r2add_20261031_e1_fm42cfg15_screen2'
assert '旧CFG队列遗漏启动（不属新主线）' in d.purpose(cfg)
assert '旧队列遗漏' in d.experiment_label(cfg,'e1')
fresh_utc = '2026-11-05T03:00:00+00:00'
remote = dict(observed_utc=fresh_utc, pilots=[dict(host='h20-1', utc=fresh_utc,
    phase='RUNNING_main', arm='m2', stage='main', gpus=[0,1,2,3], child_alive=True,
    step=120, total=4000, started_utc='2026-11-05T02:30:00+00:00')])
running, uncertain, waits = d.shared_queue_rows(remote, now)
assert len(running) == 1 and running[0]['host'] == 'h20-1' and not uncertain
assert running[0]['gpu'] == '0,1,2,3' and running[0]['progress'] == '训练更新 120/4000 步'
remote['pilots'][0]['utc'] = '2026-11-05T02:00:00+00:00'
running, uncertain, waits = d.shared_queue_rows(remote, now)
assert not running and len(uncertain) == 1
remote['pilots'][0].update(utc=fresh_utc, child_alive=False)
assert not d.shared_queue_rows(remote, now)[0]
remote['pilots'][0].update(phase='WAIT_NIGHT_WINDOW')
assert '22:00–08:00' in str(d.shared_queue_rows(remote, now)[2])
remote['pilots'][0].update(host='h20-4', phase='WAIT_FOUR_FREE_OR_OTHER_HOST')
assert '全天派工' in str(d.shared_queue_rows(remote, now)[2])
remote['pilots'][0].update(phase='WAIT_EXTERNAL_TRAINING')
assert '本节点仅候队、不占GPU' in str(d.shared_queue_rows(remote, now)[2])
local = dict(observed_utc=fresh_utc, a100_pilots=[dict(host='a100-3', utc=fresh_utc,
    phase='RUNNING_smoke50', arm='p', stage='smoke50', gpus=[0,1,2,3], child_alive=True,
    step=3, total=50, started_utc='2026-11-05T02:59:00+00:00')])
assert 'a100-3 / 0,1,2,3' in d.render(local, now) and '训练更新 3/50 步' in d.render(local, now)
local['a100_pilots'][0].update(phase='WAIT_IDLE_GPU_GROUP',stage='main',gpus=list(range(8)))
assert '需同机8张空卡；全天派工' in d.render(local, now)
assert d.retired_queue({'phase':'WAIT_FOUR_FREE'}, retired_marker=True)
assert d.retired_queue({'phase':'MOVED_TO_H20'})
sample['queues'] = {'RETIRED_PILOT':dict(phase='MOVED_TO_H20'),
                    'RETIRED_MARKER':dict(phase='WAIT_FOUR_FREE',retired=True)}
assert 'RETIRED_PILOT' not in d.render(sample, now) and 'RETIRED_MARKER' not in d.render(sample, now)
remote = dict(observed_utc=fresh_utc, blind_prompt=dict(phase='WAIT_CHECKPOINT_BINDINGS',
    utc=fresh_utc, machine='h20-4', jobs=[]))
assert d.shared_queue_rows(remote, now)[2] and not d.shared_queue_rows(remote, now)[0]
assert d.shared_queue_rows(remote, now, paused_queues=['blind_prompt']) == ([], [], [])
remote['blind_prompt']['utc'] = '2026-11-05T02:00:00+00:00'
assert d.shared_queue_rows(remote, now)[1] and not d.shared_queue_rows(remote, now)[2]
remote['blind_prompt'].update(phase='EVALUATING',utc=fresh_utc,jobs=[dict(job('BLIND_RUNNING'),
    model='ctrl42',condition='empty')])
running, uncertain, waits = d.shared_queue_rows(remote, now)
assert len(running) == 1 and 'ctrl42（无CF微调） / 空指令' in running[0]['name']
assert 'success_rate' not in str(running)
remote['connection_error'] = 'channel unavailable'
assert not d.shared_queue_rows(remote, now)[0] and d.shared_queue_rows(remote, now)[1]
remote['blind_prompt'].update(phase='PAUSED_BY_FOCUS_20261105')
assert d.shared_queue_rows(remote, now) == ([], [], [])
sample['downloads'] = {'a100':{'models':{'CANCELLED_STARVLA':{'status':'CANCELLED_BY_USER'},
    'STOPPED_STARVLA':{'status':'STOPPED_BY_USER'}}}}
assert 'CANCELLED_STARVLA' not in d.render(sample, now) and 'STOPPED_STARVLA' not in d.render(sample, now)
sample['downloads']['h20'] = {'models':{'STALE_DOWNLOAD':{'status':'DOWNLOADING', 'observed_utc':fresh_utc}}}
sample['cancelled_downloads'] = {'h20':['STALE_DOWNLOAD']}
assert 'STALE_DOWNLOAD' not in d.render(sample, now)
layer4 = d.E/'eval/blind_prompt_20261105/queue.py'
spec = importlib.util.spec_from_file_location('_paused_layer4_cpu', layer4)
q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
assert not q.paused()
original_read = q.read
try:
    q.read = lambda p: {'status':'PAUSED_BY_FOCUS_20261105'} if Path(p).name=='PAUSED_BY_FOCUS_20261105.json' else {}
    assert q.paused() and q.run() == 0 and q.supervise() == 0
finally:
    q.read = original_read
with tempfile.TemporaryDirectory(prefix='feasibility_fixture_', dir=d.HERE) as folder:
    shared = Path(folder)
    root = shared/'validation/scaleup_20261104_early_h20'
    attempt = root/'runtime/jobs/feasible_shake_bottle/attempt0'
    attempt.mkdir(parents=True)
    (attempt/'STARTED.json').write_text(json.dumps({'owner': {'pid': 45}}))
    output = root/'cf_feasibility'
    episode = output/'shake_bottle/episode000'
    episode.mkdir(parents=True)
    (episode/'result.json').write_text(json.dumps({'complete': True}))
    worker = output/'worker_shake_bottle.json'
    worker.write_text(json.dumps(dict(episode=1, step=7, variant='arm0', time=now)))
    previous_alive, previous_shared = d.probe.alive, d.probe.SHARED
    try:
        d.probe.alive = lambda who: who.get('pid') == 45
        request = dict(name='feasible_shake_bottle', component='early', phase='ALLOCATED',
                       host_key='h20-4', owner={'pid': 99}, gpu=0, utc=fresh_utc)
        progress = d.probe.feasibility_progress(shared, request)
        assert progress['episodes'] == 1 and progress['runner_alive'] and progress['step'] == 7
        snapshot = dict(observed_utc=fresh_utc, native={'h20-4':dict(observed_utc=fresh_utc,
            pool_requests=[dict(request, owner_alive_on_h204=True, progress=progress)])},
            fleet={'hosts':{'h20-4':dict(status='OK',utc=fresh_utc)}})
        rendered = d.render(snapshot, now)
        assert '专家可行性检查 · 摇瓶子' in rendered and '已完成 1/20 场；当前第2场第8步' in rendered
        (attempt/'EXIT.json').write_text(json.dumps({'returncode':0}))
        worker.write_text(json.dumps(dict(phase='complete',time=now)))
        request_dir=shared/'validation/gpu_pool_20261104/nodes/h20-4/requests'
        request_dir.mkdir(parents=True)
        (request_dir/'old.json').write_text(json.dumps(request))
        d.probe.SHARED=shared
        assert d.probe.collect(shared/'source', 'eval/missing', 'h20-4')['pool_requests'] == []
    finally:
        d.probe.alive, d.probe.SHARED = previous_alive, previous_shared

# A100 node receipts must be read as well as H20; otherwise live GPU jobs vanish.
with tempfile.TemporaryDirectory() as directory:
    root=Path(directory);node=root/'nodes/a100-2';node.mkdir(parents=True)
    (node/'CURRENT.json').write_text(json.dumps(dict(host='a100-2',utc=fresh_utc,jobs={
        'bn_live':dict(status='RUNNING',machine='a100-2',gpu='4,6')})))
    assert len(d.probe.shared_hard_pool(root,root)['jobs'])==1

receipt=dict(status='PASS',checks=['Completed jobs excluded; non-live process not called running',
 'Historical success metrics never rendered','Failed/stale source moves rows to unconfirmed',
 'Endpoint runs labelled as endpoints, not already interpolated weights',
 'Adopted live trainer is running; unverified trainer is not called idle',
 'Missing collection snapshots remain unknown while verified GPU counts are retained',
 'Late FM42 CFG screen2 job identified as old-queue omission',
 'Fresh node-authored pilot liveness accepted; stale/dead states unconfirmed; host windows displayed',
 'Retired or moved A100 pilot queues excluded',
 'Layer4 waiting bindings, stale state and live original/empty/wrong jobs distinguished',
 'Cancelled/stopped downloads excluded and cancellation receipt overrides stale DOWNLOADING snapshot',
 'Layer4 resumed by latest user decision; historical pause guard exits without GPU or shared writes',
 'A100 assigned pilot is shown independently of the retired queue; four-card smoke/eight-card formal wait distinguished',
 'Expert feasibility requests show real completed scenes/current step instead of ALLOCATED',
 'Finished feasibility workers with dead CPU request owners disappear from the current board; raw requests retained',
 'H20 external-training waits explicitly point to the live A100 P arm and the remaining C/ModA/S queue'],gpu_started=False,network_calls=0)
(Path(__file__).resolve().parent/'CPU_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
