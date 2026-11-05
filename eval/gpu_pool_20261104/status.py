"""Show the saved seven-host snapshot without starting jobs or SSH sessions."""
import argparse
import datetime as dt
import json
from pathlib import Path
import admission

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    path = ROOT/'validation/gpu_pool_20261104/fleet/STATUS.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    rows = []
    for host in admission.HOSTS:
        row = state.get('hosts', {}).get(host, {})
        window = admission.decision(host_key=host)
        phase = row.get('current', {}).get('phase', 'UNKNOWN')
        if host == 'a100-3':
            queues = []
            for label, relative in [('scale', 'training/scaleup_20261104/runtime/CURRENT.json'),
                                    ('pilot', 'training/small_pilots_20261105/runtime/CURRENT.json')]:
                current = ROOT/relative
                if current.exists():
                    queues.append(label+'='+json.loads(current.read_text()).get('phase', 'UNKNOWN'))
            phase = '; '.join(queues) or 'EXISTING_A1003_PIPELINE'
        rows.append(dict(host=host, mode=window['mode'] if 'mode' in window else 'invalid',
                         new_jobs=window['allowed'], connection=row.get('status', 'UNKNOWN'),
                         phase=phase,
                         idle_gpus=row.get('gpu', {}).get('idle_gpu_indices'),
                         observed_utc=row.get('utc')))
    if args.json:
        print(json.dumps(dict(source=str(path), rows=rows), ensure_ascii=False, indent=2))
        return
    stamp = state.get('cycle_complete_utc', state.get('heartbeat_utc'))
    local = dt.datetime.fromisoformat(stamp).astimezone(admission.BEIJING).strftime('%Y-%m-%d %H:%M:%S') if stamp else '暂无'
    print('快照更新时间(北京):', local)
    print('机器      新作业时段(北京)   当前允许  空卡(最近快照)       状态')
    for row in rows:
        mode = {'all_day':'全天', 'night':'22:00–08:00', 'paused':'暂停'}.get(row['mode'], '配置错误')
        idle = ','.join(map(str, row['idle_gpus'])) if row['idle_gpus'] is not None else '未知'
        print(f"{row['host']:<9} {mode:<15} {'是' if row['new_jobs'] else '否':<7} {idle or '无':<20} {row['connection']} / {row['phase']}")
    print('只派已批准作业；无计算进程且显存≤256MiB才算空卡。已有作业自然完成。')


if __name__ == '__main__':
    main()
