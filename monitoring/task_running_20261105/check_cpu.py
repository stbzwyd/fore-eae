"""Current-only filtering, source freshness and score omission; no GPU/network."""
import datetime as dt
import json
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
receipt=dict(status='PASS',checks=['Completed jobs excluded; non-live process not called running',
 'Historical success metrics never rendered','Failed/stale source moves rows to unconfirmed',
 'Endpoint runs labelled as endpoints, not already interpolated weights',
 'Adopted live trainer is running; unverified trainer is not called idle',
 'Missing collection snapshots remain unknown while verified GPU counts are retained',
 'Late FM42 CFG screen2 job identified as old-queue omission'],gpu_started=False,network_calls=0)
(Path(__file__).resolve().parent/'CPU_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
