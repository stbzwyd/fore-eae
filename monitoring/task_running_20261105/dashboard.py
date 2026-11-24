"""Five-minute current-work board. No historical scores and no GPU mutations."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
RUNTIME = HERE/'runtime'
BOARD = E/'task_runing.md'
BEIJING = dt.timezone(dt.timedelta(hours=8))
INTERVAL = 300
MAX_AGE = 600
sys.path.insert(0, str(E/'eval/gpu_pool_20261104'))
import admission
import status_transport
import probe
import coverage_probe


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return probe.read(path)


def retired_work():
    return read(E/'eval/queue_cleanup_20261111/RETIREMENTS.json')


def legacy_queue_key(label, current):
    source = str(current.get('source', ''))
    if label == '官方π0.5 base初始化训练' or 'official_init_20261104' in source:
        return 'official_init'
    if label == '扩大50任务评测' or 'validation/scaleup_20261104/runtime' in source:
        return 'scaleup50_fresh'
    return ''


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.partial')
    temp.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def beijing(stamp):
    try:
        return dt.datetime.fromisoformat(stamp).astimezone(BEIJING).strftime('%m-%d %H:%M')
    except (TypeError, ValueError):
        return '未记录'


def age(stamp, now):
    try:
        elapsed = now-dt.datetime.fromisoformat(stamp).timestamp()
        return max(0, elapsed) if elapsed >= -MAX_AGE else float('inf')
    except (TypeError, ValueError):
        return float('inf')


def esc(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')


def purpose(name, kind=None):
    if name.startswith('a100pilot_20261106_s_'):
        return 'S只分离：检验分开语言与状态、保留完整信息能否同时改善跟随和执行'
    if name.startswith('sep2x2dev_20261105_c_'):
        return 'C只压缩：区分64个query压缩与语言/状态分离各自的作用'
    if name.startswith('a100pilot_20261105_'):
        return 'P本地评测：先与H20既有瓶颈/旧FM结果对照，差异大再复测'
    if name == 'a100r2add_20261031_e1_fm42cfg15_screen2':
        return '旧CFG队列遗漏启动（不属新主线）；检查指令引导的执行代价'
    if 'aux03_9000' in name:
        return 'CRAFT附加损失降权0.3的9000步收尾；已取消新增评测'
    if 'bns43_' in name:
        if 'fm42' in name: return 'FM s42同批基线：为瓶颈训练种子确认提供整任务参照'
        if 'control42' in name: return '瓶颈s42同批复测：对照第一训练种子的整任务执行'
        return '瓶颈s43确认：检查第二训练种子的跟随改善能否保持整任务执行'
    if name.startswith('smallpilot_'):
        return '小数据M2/分岔帧加权与同批基线比较：看压缩是否足够、加权是否有额外收益'
    if 'i1e4w01' in name:
        return 'E4(w0.1)端点复测：给模型插值建立同批步骤/整任务参照'
    if 'i2press43' in name:
        return 'press s43端点复测：给模型插值建立同批步骤参照'
    if name.startswith('ainterp_'):
        return 'FM基线复测：给模型插值建立同机同批参照'
    if 'cfg' in name:
        return '已有CFG整任务对照收尾：检查强化指令引导的执行代价'
    return '已登记'+('步骤跟随评测' if kind == 'e0' else '整任务评测' if kind == 'e1' else '实验')


def experiment_label(name, kind=None):
    panel = '步骤评测 E0' if kind == 'e0' else '整任务 E1' if kind == 'e1' else '评测'
    if name.startswith('a100pilot_20261106_s_'): return 'S只分离 · '+panel
    if name.startswith('sep2x2dev_20261105_c_'): return 'C只压缩 · '+panel
    if name.startswith('a100pilot_20261105_'):
        model = 'P普通结构' if '_p_' in name else '瓶颈s42' if '_bn42_' in name else '旧FM s42'
        return model+' · '+panel+('（单场冒烟）' if 'smoke' in name else '（A100同批）')
    if name == 'a100r2add_20261031_e1_fm42cfg15_screen2':
        return 'FM s42 + CFG1.5 · '+panel+'（旧队列遗漏）'
    if 'aux03_9000' in name: return 'AUX03 /9000 · '+panel+' 第二轮'
    if 'bns43_' in name:
        model = '瓶颈 s43' if 'control43' in name else '瓶颈 s42' if 'control42' in name else 'FM s42'
        return model+' · '+panel+'（s43确认批）'
    if 'i1e4w01' in name: return 'E4 w0.1端点 · '+panel
    if 'i2press43' in name: return 'press s43端点 · '+panel
    if name.startswith('ainterp_'): return ('FM s43' if 'fm43' in name else 'FM s42')+' · '+panel+'（插值基线）'
    if 'cfg15' in name: return 'FM s42 + CFG1.5 · '+panel+'（screen2）'
    return name


def eta(job, now):
    p = job.get('progress', {})
    done, total = p.get('episodes'), p.get('expected')
    if not isinstance(done, int) or not isinstance(total, int) or done < 5 or done >= total:
        return '待更多进度'
    elapsed = age(job.get('started_utc'), now)
    if not 60 < elapsed < 7*86400:
        return '待更多进度'
    seconds = elapsed/done*(total-done)
    return '约'+dt.datetime.fromtimestamp(now+seconds, BEIJING).strftime('%m-%d %H:%M')+'（均速外推）'


def get_remote():
    # Collect native and shared task files in one target payload. Transport
    # fallback is handled separately; this probe never launches GPU workloads.
    code = ('import json\n'
        "native = {'__name__': 'native_dashboard_probe'}\n"
        'exec('+repr((HERE/'probe.py').read_text())+', native)\n'
        "batch = {'__name__': 'coverage_dashboard_probe'}\n"
        'exec('+repr((HERE/'coverage_probe.py').read_text())+', batch)\n'
        'result = native["collect"]('+repr('/home/yandong.wang/a100root'+str(E))+
        ', "eval/craft_h20_20261101", "h20-4")\n'
        'result["coverage_training"] = batch["collect"]('+repr(str(E))+
        ', shared="/data/yandong.wang/workspace/fore/h20_shared_20261104", canonical='+
        repr('/home/yandong.wang/a100root'+str(E))+')\n'
        'result["ioq_training"] = batch["collect"]('+repr(str(E))+
        ', shared="/data/yandong.wang/workspace/fore/h20_shared_20261104", canonical='+
        repr('/home/yandong.wang/a100root'+str(E))+', rel="training/textquery_20261109")\n'
        'result["nocf_training"] = batch["collect"]('+repr(str(E))+
        ', shared="/data/yandong.wang/workspace/fore/h20_shared_20261104", canonical='+
        repr('/home/yandong.wang/a100root'+str(E))+', rel="training/nocf_20261110")\n'
        'print(json.dumps(result, ensure_ascii=False))\n')
    command = ['python3', '-c', code]
    try:
        result = status_transport.run_status('h20-4', command, timeout=45)
        if result.returncode:
            raise RuntimeError(result.stderr[-800:])
        value = json.loads(result.stdout)
        atomic(RUNTIME/'LAST_H20.json', value)
        return value
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        value = read(RUNTIME/'LAST_H20.json')
        return dict(value, connection_error=str(error), failed_at_utc=utc())


def retired_queue(current, retired_marker=False):
    return retired_marker or current.get('phase') in {'MOVED_TO_H20','MOVED_TO_MULTIHOST'}


def collect():
    fleet = read(E/'validation/gpu_pool_20261104/fleet/STATUS.json')
    # Fleet publishes one host at a time. Retain only missing hosts from the
    # prior dashboard snapshot with their ORIGINAL timestamps; normal expiry applies.
    previous_hosts = read(RUNTIME/'LAST_FLEET_HOSTS.json') or read(RUNTIME/'SNAPSHOT.json').get('fleet', {}).get('hosts', {})
    for host, previous in previous_hosts.items():
        fleet.setdefault('hosts', {}).setdefault(host, previous)
    atomic(RUNTIME/'LAST_FLEET_HOSTS.json', fleet.get('hosts', {}))

    local = probe.collect(E, 'eval/a100_eval_20261030', 'a100-3')
    pilot_root = E/'eval/pilots_a100_20261105'
    pilot_state = read(pilot_root/'runtime/CURRENT.json')
    pilot_manifest = {j['name']:j for j in read(pilot_root/'MANIFEST.json').get('jobs', [])}
    for name, value in pilot_state.get('jobs', {}).items():
        if value.get('status') not in ('RUNNING', 'STARTING'):
            continue
        job = pilot_manifest[name]
        attempt = pilot_root/'runtime/jobs'/name/('attempt'+str(value.get('attempt', 0)))
        started = read(attempt/'STARTED.json')
        progress = read(Path(started.get('out', job['out']))/'summary.json')
        progress.setdefault('episodes', 0)
        progress.setdefault('expected', len(job['tasks'])*len(job['episodes']))
        local.setdefault('jobs', []).append(dict(name=name, kind=job['kind'], status='RUNNING',
            gpu=job['gpu'], runner_alive=probe.alive(started.get('owner', {})),
            started_utc=started.get('utc'), progress=progress))
    remote = get_remote()
    queues = {}
    for label, rel in [('小数据M2/分岔帧加权', 'training/small_pilots_20261105/runtime'),
                       ('扩大FM与瓶颈训练', 'training/scaleup_20261104/runtime'),
                       ('官方π0.5 base初始化训练', 'training/official_init_20261104/runtime'),
                       ('扩大50任务评测', 'validation/scaleup_20261104/runtime'),
                       ('扩充push配对/打包', 'training/scaleup_20261104/recovery_runtime')]:
        current = read(E/rel/'CURRENT.json')
        retired = ('small_pilots_20261105' in rel and
                   (E/'training/small_pilots_20261105/A100_RETIRED.json').exists())
        if retired_queue(current, retired):
            continue
        if current:
            current['source'] = str(E/rel/'CURRENT.json')
            current['verified_child_alive'] = probe.alive(current.get('child', {}))
            if (legacy_queue_key(label, current) in retired_work().get('retired_queue_keys', [])
                    and not current['verified_child_alive']):
                continue
            queues[label] = current
    active = read(E/'training/scaleup_20261104/CF_RECOVERY_ACTIVE.json')
    manifest = read(active.get('manifest', E/'validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json'))
    cf = {}
    if manifest.get('results_path'):
        root = Path(manifest['results_path'])
        cf = dict(completed_candidates=len(list(root.glob('*/*/result.json'))),
                  technical_errors=len(list(root.glob('*/*/error.json'))), total=800,
                  source=str(root), observed_utc=utc())
    a100_pilots = []
    for path in (E/'training/small_pilots_20261105/runtime_a100/nodes').glob('*/CURRENT.json'):
        value = read(path)
        if value:
            if value.get('host') == 'a100-3':
                value['child_alive'] = probe.alive(value.get('child', {}))
            metric = read(value.get('step_file', path.parent/'missing.json'))
            value['step'] = metric.get('step', value.get('step', 0))
            arm, stage = value.get('arm'), value.get('stage')
            if arm and stage:
                started = read(E/'training/small_pilots_20261105/runtime_a100/arms'/arm/'jobs'/stage/'STARTED.json')
                value['started_utc'] = started.get('started_utc')
            a100_pilots.append(value)
    recovery_root = E/'training/scaleup_20261104/recovery_20261105_tmp/runtime'
    recovery = read(recovery_root/'CURRENT.json')
    if recovery.get('stage') == 'push_collect':
        folder = recovery_root/'jobs/push_collect'/('attempt'+str(recovery.get('attempt', 0)))
        receipt = read(folder/'STARTED.json')
        command = receipt.get('command', [])
        recovery['gpus'] = command[command.index('--gpus')+1] if '--gpus' in command else '?'
        recovery['started_utc'] = receipt.get('started_utc')
        recovery['exit_recorded'] = (folder/'EXIT.json').exists()
    return dict(observed_utc=utc(), fleet=fleet, native={'a100-3':local, 'h20-4':remote}, push_recovery=recovery,
                coverage_training=coverage_probe.collect(E),
                ioq_training=coverage_probe.collect(E, rel="training/textquery_20261109"),
                nocf_training=coverage_probe.collect(E, rel="training/nocf_20261110"),
                ioq_eval=[read(p) for p in (E/"validation/ioq_20261109/nodes").glob("*/CURRENT.json")],
                coverage_eval=[read(p) for p in (E/"validation/coverage_20261109/nodes").glob("*/CURRENT.json")],
                closed_loop_eval=[read(p) for p in (E/"validation/closed_loop_20261110/nodes").glob("*/CURRENT.json")],
                selectivity_eval=[read(p) for p in (E/"validation/selectivity_20261110/nodes").glob("*/CURRENT.json")],
                scaleup50_reuse_eval=[read(p) for p in (E/"validation/scaleup50_reuse_20261110/nodes").glob("*/CURRENT.json")],
                exec25_oldscene_eval=[read(p) for p in (E/"validation/exec25_oldscene_20261111/nodes").glob("*/CURRENT.json")],
                hist50_decline_repeat_eval=[read(p) for p in (E/"validation/hist50_decline_repeat_20261113/nodes").glob("*/CURRENT.json")],
                core_decline_repeats_eval=[read(p) for p in (E/"validation/core_decline_repeats_20261112/nodes").glob("*/CURRENT.json")],
                core_mainrest480_eval=[read(p) for p in (E/"validation/core_mainrest480_20261112/nodes").glob("*/CURRENT.json")],
                scaleup50_x100_eval=[read(p) for p in (E/"validation/scaleup50_x100_20261112/nodes").glob("*/CURRENT.json")],
                unseen_e0=dict(nodes=[read(p) for co in ['unseen_e0_20261106','added8_e0_20261106'] for p in (E/'validation'/co/'nodes').glob('*/CURRENT.json')],
                    progress=read(E/'validation/unseen_e0_20261106/PROGRESS.json')),
                p_continuation=read(E/'training/p_continue_20261107/runtime/CURRENT.json'),
                p_benchmarks=[read(p) for p in (E/'validation/p_continue_20261107/nodes').glob('*/CURRENT.json')],
                scale_multihost=read(E/'training/scaleup_20261104/multihost_runtime/CURRENT.json'),
                scale_data_transfer=read(E/'transfers/scaleup_cf_20261106/CURRENT.json'),
                a100_hard_pool=probe.shared_hard_pool(E,E/'validation/hard3_20261105/a100_runtime'),
                bn42_confirmation=probe.shared_hard_pool(E,E/'validation/bn42_confirm_20261105/runtime'),
                continuation_evaluation=probe.shared_hard_pool(E,E/'validation/bn42_continue_20261106/eval_runtime'),
                blank_pcs=probe.shared_hard_pool(E,E/'validation/blank_pcs_20261106'),
                a100_pilots=a100_pilots,
                bn42_continuation=dict(current=read(E/'training/bn42_continue_20261106/runtime/CURRENT.json'),
                    supervisor=read(E/'training/bn42_continue_20261106/runtime/SUPERVISOR.json'),
                    step=read(E/'training/bn42_continue_20261106/runtime/STEP.json'),
                    exit=read(E/'training/bn42_continue_20261106/runtime/EXIT.json')),
                cf_extra26=dict(nodes=[read(p) for p in (E/'validation/cf_expand26_20261106/runtime').glob('*/CURRENT.json')],
                    probe=read(E/'validation/cf_expand26_20261106/PROBE_STATUS.json'),
                    bulk=read(E/'validation/cf_expand26_20261106/BULK_STATUS.json'),
                    ready=read(E/'validation/cf_expand26_20261106/PACK_READY.json'),
                    failure=read(E/'validation/cf_expand26_20261106/PACK_FAILURE.json')),
                queues=queues, cf=cf,
                paused_queues=['blind_prompt'] if read(E/'eval/blind_prompt_20261105/PAUSED_BY_FOCUS_20261105.json').get(
                    'status') == 'PAUSED_BY_FOCUS_20261105' else [],
                cancelled_downloads=probe.download_cancellations(E),
                downloads={'a100':probe.downloads(E),
                           'h20':remote.get('downloads', {})})


def shared_queue_rows(remote, now, paused_queues=()):
    running, uncertain, waits = [], [], []
    transport_fresh = (not remote.get('connection_error') and
                       age(remote.get('observed_utc'), now) <= MAX_AGE)
    arm_names = {'m2': 'M2只压缩', 'moda': '改法A分岔帧加权',
                 'plain': 'P普通结构', 'seponly': 'S只分离', 'componly': 'C只压缩',
                 'p': 'P普通结构', 'c': 'C只压缩', 's': 'S只分离'}
    objectives = {'m2': '检验64个query压缩是否足够：全部可看指令、单次VLM',
                  'moda': '检验分岔窗口占CF抽样1/3能否改善细粒度跟随'}
    for value in remote.get('pilots', []):
        phase = value.get('phase') or ''
        if (not phase or phase in ('TRAINING_TERMINAL', 'COMPLETE', 'FAILED') or
                phase.startswith(('PAUSED_', 'CANCELLED_', 'STOPPED_'))):
            continue
        host, arm, stage = value.get('host', 'H20'), value.get('arm'), value.get('stage') or ''
        name = '小数据 '+arm_names.get(arm, arm or '训练队列')+(' / '+stage if stage else '')
        fresh = transport_fresh and age(value.get('utc'), now) <= MAX_AGE
        if phase.startswith(('RUNNING_', 'ADOPTING_')):
            total = value.get('total') or {'smoke50': 50, 's1': 1000, 'main': 4000}.get(stage, '?')
            row = dict(host=host, gpu=','.join(map(str, value.get('gpus') or ['?'])), name=name,
                workload='train', purpose=objectives.get(arm, '同配方小数据比较结构与细粒度指令跟随'),
                progress=f"训练更新 {value.get('step', '?')}/{total} 步", started=beijing(value.get('started_utc')),
                eta=eta(dict(progress={'episodes':value.get('step'), 'expected':total},
                             started_utc=value.get('started_utc')), now), observed=beijing(value.get('utc')))
            if fresh and value.get('child_alive') is True:
                running.append(row)
            else:
                row['eta'] = '节点心跳过期/连接失败' if not fresh else '节点未确认训练子进程存活'
                uncertain.append(row)
        elif not fresh or not phase.startswith('WAIT_'):
            uncertain.append(dict(host=host, name=name, observed=beijing(value.get('utc')),
                eta=('节点心跳过期/连接失败；最后状态 ' if not fresh else '控制器状态 ')+phase))
        else:
            window = '全天派工' if host in ('h20-4', 'a100-2', 'a100-3') else '22:00–08:00（北京）派工'
            cards_needed = len(value.get('gpus') or []) or 4
            detail = (stage+'；' if stage else '')+f'需同机{cards_needed}张空卡；'+window
            if phase == 'WAIT_EXTERNAL_TRAINING':
                targets = '; '.join(arm_names.get(a,a)+'→'+v.get('assigned_host','其它节点')
                    for a,v in (value.get('external_assignments') or {}).items())
                detail = '外部分配：'+(targets or '已有任务在其它节点执行')+'；本节点仅候队、不占GPU；ModA在S后；'+window
            waits.append([host+' '+name, phase, detail,
                          beijing(value.get('utc'))])
    value = {} if 'blind_prompt' in paused_queues else remote.get('blind_prompt', {})
    phase = value.get('phase') or ''
    if (phase and phase not in ('COMPLETE', 'COMPLETE_WITH_FAILURES', 'FAILED') and
            not phase.startswith(('PAUSED_', 'CANCELLED_', 'STOPPED_'))):
        host = value.get('machine') or 'h20-4'
        fresh = transport_fresh and age(value.get('utc'), now) <= MAX_AGE
        active = []
        for job in value.get('jobs', []):
            p = job.get('progress', {})
            if job.get('status') != 'RUNNING' or p.get('complete') is True:
                continue
            active.append(job)
            model = {'ctrl42':'ctrl42（无CF微调）', 'fm42':'FM42', 'bn42':'瓶颈s42',
                     'bn43':'瓶颈s43'}.get(job.get('model'), job.get('model') or job['name'])
            condition = {'original':'原指令', 'empty':'空指令', 'wrong':'错指令'}.get(
                job.get('condition'), job.get('condition') or '')
            row = dict(host=host, gpu=str(job.get('gpu', '?')), name='第4层 '+model+' / '+condition,
                workload='eval', purpose='同模型、同场景比较原/空/错指令下的整任务执行，测语言依赖',
                progress=f"{p.get('episodes', '?')}/{p.get('expected') or 80} 场",
                started=beijing(job.get('started_utc')), eta=eta(job, now), observed=beijing(value.get('utc')))
            if fresh and job.get('runner_alive') is True:
                running.append(row)
            else:
                row['eta'] = '队列心跳过期/连接失败' if not fresh else '评测子进程未核实'
                uncertain.append(row)
        if not active:
            if fresh and phase.startswith('WAIT_'):
                waits.append(['H20-4 第4层原/空/错指令评测', phase,
                              's43整任务之后、优先hard；已就绪四卡训练优先；4模型×3指令×80场', beijing(value.get('utc'))])
            else:
                uncertain.append(dict(host=host, name='第4层原/空/错指令评测',
                    observed=beijing(value.get('utc')), eta=('队列心跳过期/连接失败；' if not fresh else '')+'最后状态 '+phase))
    return running, uncertain, waits


def coverage_rows(snapshot, now):
    """A/B/C/D batch: distinguish queue, initialization, and real updates."""
    remote = snapshot.get('native', {}).get('h20-4', {})
    sources = [(snapshot.get('coverage_training', {}), False),
               (remote.get('coverage_training', {}), True),
               (snapshot.get('ioq_training', {}), False),
               (remote.get('ioq_training', {}), True),
               (snapshot.get('nocf_training', {}), False),
               (remote.get('nocf_training', {}), True)]
    selected = {}
    for source, is_remote in sources:
        transport_ok = (age(source.get('observed_utc'), now) <= MAX_AGE and
                        not (is_remote and remote.get('connection_error')))
        for job in source.get('jobs', []):
            priority = (job.get('status') != 'QUEUED',
                        coverage_probe.timestamp(job.get('heartbeat_utc') or job.get('terminal_utc') or job.get('assigned_utc')),
                        transport_ok)
            if job['name'] not in selected or priority > selected[job['name']][0]:
                selected[job['name']] = (priority, job, transport_ok, source.get('observed_utc'))
    running, uncertain, waits = [], [], []
    host_names = {value: key for key, value in admission.HOSTS.items()}
    for _, job, transport_ok, observed in sorted(selected.values(), key=lambda row: row[1].get('priority', 99)):
        name, group = job['name'], job.get('group', '?')
        model = '普通FM' if job.get('model') == 'plain' else '瓶颈'
        dataset = {'curve4': '4任务', 'curveall': '扩大覆盖', 'small8': '8任务'}.get(job.get('dataset'), '?')
        label = f"{group}组 {dataset} {model} s{job.get('seed', '?')}"
        purpose_text = 'CF训练覆盖扩展：同数据、同预算比较普通结构和瓶颈；不预设曲线单调'
        if group == 'B':
            purpose_text = '第二训练种子确认：8任务数据上普通结构与瓶颈的差异是否复现'
        elif group == 'C':
            if name.startswith('qlr3_'):
                label += ' query LR×3'
                purpose_text = '只提高新query学习率3倍；主干学习率不变；仅开发集选配置'
            else:
                label += f" {job.get('query_count')}+{job.get('query_count')} query"
                purpose_text = '比较瓶颈query容量；仅开发集选配置，held8留到最终一次'
        elif group == 'IOQ':
            label = 'IOQ纯指令query 瓶颈 s42'
            purpose_text = '技能query只读取指令文字；检验同预算下的细粒度跟随与原执行保持'
        elif group == 'R1':
            label = 'R1 无CF '+model+' s42'
            purpose_text = '100%同源基础数据：区分CF混合的作用与双路结构自身的执行收益'
        elif group == 'D':
            label += ' Muon'
            purpose_text = 'Transformer矩阵Muon小试，其余AdamW；仅开发集探索，50步不代表无遗忘'
        host = host_names.get(job.get('host'), job.get('host') or '待派工')
        status, stage = job.get('status'), job.get('stage', '')
        if status == 'COMPLETE' or str(status).startswith(('CANCELLED', 'RETIRED', 'STOPPED', 'FROZEN')):
            continue
        if (name in retired_work().get('retired_training_names', [])
                and status not in ('STARTED', 'RUNNING') and not job.get('trainer_pid')):
            continue
        if job.get('dispatch_paused') or str(status).startswith('PAUSED'):
            waits.append([label, '已暂停（不占GPU）', '按当前研究优先级暂停新派工', beijing(observed)])
            continue
        if status == 'WAIT_EXTERNAL' or str(job.get('host', '')).startswith('external:'):
            target = '等待IOQ先领取4张空卡' if job.get('host') == 'external:ioq_priority' else '等待A100整机空8卡或既定H20兜底'
            waits.append([label, 'WAIT_EXTERNAL（未占GPU）', target, beijing(observed)])
            continue
        if status == 'QUEUED' and group == 'IOQ':
            nodes = {}
            for source, is_remote in sources:
                for node in source.get('nodes', []):
                    if node.get('job') != name: continue
                    key = node.get('host', '?')
                    if coverage_probe.timestamp(node.get('utc')) >= coverage_probe.timestamp(nodes.get(key, {}).get('utc')):
                        nodes[key] = node
            for key, node in sorted(nodes.items()):
                fresh_node = age(node.get('utc'), now) <= MAX_AGE
                phase = node.get('phase', 'UNKNOWN')
                waits.append([label+' @ '+host_names.get(key,key), phase+('（未占GPU）' if fresh_node else '（快照过期）'),
                    '等待4张真空卡；50步冒烟→S1 1000→main9000；已有控制器不等于已训练', beijing(node.get('utc'))])
            if not nodes:
                waits.append([label, '已注册，节点状态待读取（未确认占卡）', purpose_text, beijing(observed)])
            continue
        if status == 'QUEUED':
            order = '；H20-2两组4卡独立等真空闲，前200批CF=0' if group == 'R1' else '；A>B>C>D'
            waits.append([label, '已注册，待就绪/空卡', purpose_text+'；S1 1000＋主训练9000'+order, beijing(observed)])
            continue
        if status in ('ASSIGNED', 'TRANSITION'):
            assigned = ','.join(map(str, job.get('gpus', []))) or '?'
            waits.append([label+' @ '+host, status, purpose_text+'；下一阶段 '+stage+
                '；已分配GPU '+assigned+'（可能在阶段间保留）', beijing(job.get('heartbeat_utc') or observed)])
            continue
        metric = job.get('metrics') or {}
        step = metric.get('step')
        total = job.get('total', '?')
        gpu = ','.join(map(str, job.get('gpus', []))) or '?'
        current_gpu = job.get('gpu_verified_indices', [])
        allocated_active_gpu = job.get('allocated_active_gpu_indices', [])
        fresh = transport_ok and age(job.get('heartbeat_utc'), now) <= MAX_AGE
        child_matches = bool(job.get('current_child') and job.get('current_child') == job.get('started_runner'))
        active_stage = job.get('phase') == 'RUNNING_'+stage
        metric_fresh = isinstance(step, int) and age(metric.get('utc'), now) <= MAX_AGE
        progress = f'{stage} · 实际更新 {step}/{total}步' if isinstance(step, int) else stage+' · 数据加载/编译，尚无训练更新记录'
        if metric.get('utc'):
            progress += '；STEP '+beijing(metric['utc'])
        row = dict(host=host, gpu=gpu, name=label+' / '+stage, purpose=purpose_text,
                   progress=progress, started=beijing(job.get('started_utc')),
                   eta='初始化后按实际更新估计', observed=beijing(job.get('heartbeat_utc')),
                   workload='train_init')
        if status == 'FAILED':
            row['eta'] = '阶段失败：'+job.get('error', '')[-220:]
            uncertain.append(row)
        elif not fresh or not child_matches or not active_stage:
            row['eta'] = ('心跳/连接过期；' if not fresh else '本阶段训练子进程尚未确认；')+progress
            uncertain.append(row)
        elif isinstance(step, int) and (not metric_fresh or not (current_gpu or allocated_active_gpu) or metric.get('finite') is False):
            row['eta'] = ('STEP过期；' if not metric_fresh else '分配卡没有GPU计算记录；' if not (current_gpu or allocated_active_gpu) else '训练数值非有限；')+progress
            uncertain.append(row)
        elif metric_fresh:
            row['workload'] = 'train'
            row['gpu'] = ','.join(map(str, current_gpu or allocated_active_gpu))
            if not current_gpu:
                row['progress'] += '；按分配卡与STEP核实（GPU PID未直接匹配）'
            row['eta'] = eta(dict(progress={'episodes':step, 'expected':total}, started_utc=job.get('started_utc')), now)
            if group == 'R1' and isinstance(step, int) and step < 200:
                row['eta'] = '冒烟后用正式阶段前200步估时' if stage == 'smoke50' else '待本阶段前200步实测；不按旧臂速度报时'
            if isinstance(total, int) and step >= total:
                row['eta'] = '更新完成，等待本阶段保存/收尾'
            running.append(row)
        elif job.get('trainer_pid'):
            row['progress'] += '；已分配GPU '+gpu
            running.append(row)
        else:
            row['eta'] = '尚无训练器PID；'+progress
            uncertain.append(row)
    return running, uncertain, waits



def ioq_eval_rows(snapshot, now, group='ioq'):
    """Read the existing shared A100 node receipts; never start eval or SSH."""
    date = '20261113' if group == 'hist50_decline_repeat' else '20261112' if group in ('core_mainrest480','scaleup50_x100','core_decline_repeats') else '20261111' if group == 'exec25_oldscene' else '20261110' if group in ('closed_loop','selectivity','scaleup50_reuse') else '20261109'
    queue_root = E/'validation'/f'{group}_{date}'
    snapshot_key = group+'_eval'
    definitions = {j['name']:j for j in read(queue_root/('ACTIVE_MANIFEST.json' if group == 'hist50_decline_repeat' else 'MANIFEST.json')).get('jobs', [])}
    final_manifest = read(queue_root/'final_20261110/FINAL_MANIFEST.json') if group == 'ioq' else {}
    final_decision = read(queue_root/'final_20261110/DECISION.json') if group == 'ioq' else {}
    definitions.update({j['name']: j for j in final_manifest.get('jobs', [])})
    if group == 'closed_loop':
        definitions.update({j['name']: j for j in read(queue_root/'core160_parallel_20261111/MANIFEST.json').get('jobs', [])})
    freeze_active = read(E/'eval/experiment_freeze_20261111/FREEZE.json').get('status') == 'EXPERIMENTS_FROZEN_BY_USER'
    cleanup = retired_work()
    retired_names = set(cleanup.get('retired_eval_names', []))
    definitions = {name: value for name, value in definitions.items() if name not in retired_names}
    selected = {}
    for node in snapshot.get(snapshot_key, []):
        for name, job in node.get('jobs', {}).items():
            owner_node = job.get('host') == node.get('host')
            priority = (owner_node, coverage_probe.timestamp(node.get('utc')))
            if name not in selected or priority > selected[name][0]:
                selected[name] = (priority, node, job)
    if group in ('exec25_oldscene','core_mainrest480','scaleup50_x100','core_decline_repeats','hist50_decline_repeat'):
        # Registration alone is not a live worker. Show unobserved jobs as waiting.
        for name, definition in definitions.items():
            if name not in selected:
                selected[name] = ((False, 0), {'host': definition.get('assigned_host')},
                                  {'status': 'WAIT_CONTROLLER', 'host': definition.get('assigned_host')})
    running, uncertain, waits = [], [], []
    counts = {}
    for name, (_, node, job) in selected.items():
        status = job.get('status', 'UNKNOWN')
        terminal = read(queue_root/'jobs'/name/'TERMINAL.json')
        if terminal:
            status = terminal.get('status', status)
        if name in retired_names and status not in ('RUNNING', 'STARTING'):
            continue
        counts[status] = counts.get(status, 0)+1
        if status not in ('RUNNING', 'STARTING'): continue
        definition = definitions.get(name, {})
        summary = read(definition.get('summary', '')) or job.get('summary') or {}
        if summary.get('complete'): continue
        if group == 'selectivity':
            descriptor = read(definition.get('descriptor',''))
            progress = read(Path(descriptor.get('out','/__missing__'))/('attempt'+str(job.get('attempt',0)))/'PROGRESS.json')
            summary = dict(summary, episodes=progress.get('done',0), expected=progress.get('total',320))
        start = read(queue_root/'jobs'/name/('attempt'+str(job.get('attempt',0)))/'STARTED.json')
        panel = definition.get('panel', '?')
        label = ('IOQ判读 / ' if group=='ioq' else '覆盖/种子验证 / ')+definition.get('model', name)+' / '+panel+' / '+name.split('__')[-1]
        purpose_text = ('纯指令query与同步数P/完整瓶颈比较；added8作开发判读' if panel=='added8' else '开发判读已通过；held8两轮仅作一次最终报告' if panel=='held8' else 'IOQ原步骤与整任务执行保持检查') if group=='ioq' else 'CF覆盖扩展与第二训练种子验证：细粒度跟随及原任务保持'
        if group == 'closed_loop':
            label = '闭环补测 / '+definition.get('model', name)+' / '+panel
            purpose_text = {'core160':'同场景原任务执行：补齐B0起点及无CF对照',
                'held160':'未给CF示范任务的整任务执行，原指令8任务×20场',
                'hard3':'无CF对照在三个随机化任务上的原能力',
                'blank80':'无CF对照原/空指令语言依赖',
                'held8_r0':'无CF对照在CF未见任务上换命令的步骤跟随'}.get(panel, definition.get('purpose','闭环补测'))
            if definition.get('freeze_parent_job'):
                label += ' / '+definition.get('task', name.split('__task_')[-1])
                purpose_text = 'nocf core160原160场按任务并行；场景/噪声不变，非新增实验'
        elif group == 'selectivity':
            label = '选择性响应离线分析 / '+definition.get('model', name)
            purpose_text = 'core步骤边界/中段代理分层；不含held8，不是行为成功率'
        elif group == 'scaleup50_reuse':
            label = '50任务整任务 / '+definition.get('model',name)+' / '+definition.get('task',name)
            purpose_text = '旧50×20场景、执行50步；扩大plain与瓶颈对比，复用历史B0'
        elif group == 'exec25_oldscene':
            label = '旧场景执行25步 / '+definition.get('model',name)+' / '+definition.get('task',name)
            purpose_text = 'B0/扩大plain/扩大瓶颈同旧场景，只改执行50→25步；区分执行粒度与场景影响'
        elif group == 'scaleup50_x100':
            label = '50×100 / '+definition.get('model',name)+' / '+definition.get('task',name)+' / '+('补齐前20' if definition.get('stage')=='first20' else '后80')
            purpose_text = '固定权重与execute50历史协议；先保留完整总表，再验证前20选出的亮点任务'
        elif group == 'hist50_decline_repeat':
            label = 'execute50退化复测 / '+definition.get('model',name)+' / '+definition.get('task',name)+' / r1'
            purpose_text = '原100场下降至少10pp任务；仅双路新噪声一次，B0/普通引用历史'
        elif group == 'core_decline_repeats':
            label = '下降任务复测 / '+definition.get('model',name)+' / '+definition.get('task',name)+' / 噪声r'+str(definition.get('replicate','?'))
            purpose_text = '四任务同100场景、三模型，新噪声重复1/2；区分原退化是否稳定，保留所有轮次'
        elif group == 'core_mainrest480':
            label = 'core独立复核 / '+definition.get('model',name)+' / '+definition.get('task',name)
            purpose_text = '原core场景池ep40–99；五模型同任务同机，复核执行增益能否推广到未评场景'
        row = dict(host=job.get('host', node.get('host','?')), gpu=str(job.get('gpu','?')),
            name=label, workload='eval', purpose=purpose_text,
            progress=f"{summary.get('episodes',0)}/{summary.get('expected',20)} 场",
            started=beijing(start.get('utc')), observed=beijing(node.get('utc')),
            eta=eta(dict(progress=summary,started_utc=start.get('utc')), now))
        if job.get('execution_partition') and not definition.get('freeze_parent_job'):
            row['eta'] = '已拆为同一160场的任务分片；按分片进度估算'
            row['purpose'] += '；当前任务结束后交接，其余任务并行'
        if group == 'selectivity':
            row['workload']='offline_probe'
            row['progress']=f"{summary['episodes']}/{summary['expected']} 帧"
        if age(node.get('utc'),now)<=MAX_AGE and job.get('host')==node.get('host'):
            running.append(row)
        else:
            row['eta']='节点心跳过期/非所有者节点；'+row['progress']; uncertain.append(row)
    if selected:
        waiting = sum(v for k,v in counts.items() if k not in ('RUNNING','STARTING','COMPLETE','FAILED','DELEGATED')
                      and not k.startswith(('PAUSED', 'CANCELLED', 'STOPPED', 'RETIRED', 'FROZEN')))
        queue_label = f'IOQ评测（{len(definitions)}项登记）' if group=='ioq' else 'A/B覆盖与种子评测'
        final_note = ('开发判读已通过，held8两轮已放行' if final_manifest.get('jobs') else '开发判读未晋级，不跑held8' if final_decision.get('status') == 'NO_ADVANCE' else 'held8等added8两轮与core160判读，尚未派工')
        if 'ioq_held8' in cleanup.get('retired_queue_keys', []):
            final_note = '仅收尾added8与core160，后续扩面已取消'
        if freeze_active:
            final_note = 'core160用户停止；只让已在跑added8收尾，其余冻结'
        queue_note = ('added8开发比较及原能力保持；'+final_note) if group=='ioq' else '已就绪模型自动评测；当前结果与失败记录分开保留'
        if group == 'closed_loop':
            queue_label = f'闭环补测（{len(definitions)}项登记）'
            queue_note = '无CF core→blank→hard→held160；权重未就绪不阻塞现有模型'
            if freeze_active:
                queue_note = '仅nocf瓶颈core160/held160/hard3/blank80；core按任务并行，其余未开始项冻结'
        elif group == 'selectivity':
            queue_label = '选择性响应离线分析（5模型）'
            queue_note = '低于主线/s43/IOQ；每机至多1卡；held8缺RGB，不算完成'
        elif group == 'scaleup50_reuse':
            queue_label = '50任务整任务扩面（两模型×50项）'
            queue_note = '旧冻结面板、每模型1000场；按已通过的首场状态持续派工；不混入25步主表'
            if freeze_active:
                queue_note += '；11-13北京12:00停止剩余作业，按完整任务交集报告'
        elif group == 'exec25_oldscene':
            queue_label = '旧场景执行25步诊断（3模型×8任务，480场）'
            queue_note = '同任务三模型同节点，ep0–19；先确认真实调用间隔25，再派余项；无新训练'
            if counts.get('WAIT_EXEC25_SMOKE'):
                queue_note += '；等待单场冒烟结果，尚未全量开测'
            elif counts.get('WAIT_FULL_RELEASE'):
                queue_note += '；冒烟通过，等待全量派工放行'
            elif counts.get('WAIT_CONTROLLER'):
                queue_note += '；已登记，尚未取得节点运行心跳'
        if group == 'hist50_decline_repeat':
            queue_label = 'execute50退化任务仅双路复测（5项/500场）'
            queue_note = 'RGB排序/交接积木/交接麦克风/药瓶/多瓶抓取，仅双路新噪声；B0和普通复用历史'
        if group == 'core_decline_repeats':
            queue_label = '下降任务两轮复测（24项/2400场）'
            queue_note = '交接/药瓶/订书机/大小排序，B0与扩大两臂，execute25；同场景新噪声，等待真空卡'
        if group == 'core_mainrest480':
            queue_label = 'core独立复核（五模型各480场）'
            queue_note = '原core场景池ep40–99，execute25；五模型各480场，当前第一优先，旧结果全部保留'
        if group == 'scaleup50_x100':
            queue_label = '50任务×100（扩大plain/瓶颈各5000场）'
            queue_note = 'core优先；复用旧完整场次只补缺口；前20选Top5、后80确认，全50总表保留；旧队列继续暂停'
        if waiting and group not in cleanup.get('retired_queue_keys', []):
            waits.append([queue_label, f"待派工/待权重 {waiting} 项", queue_note,
                          beijing(max((node.get('utc','') for node in snapshot.get(snapshot_key,[])),default=None))])
        for node in snapshot.get(snapshot_key,[]):
            if waiting and group not in cleanup.get('retired_queue_keys', []) and str(node.get('resource_gate','')).startswith('WAIT'):
                waits.append([queue_label+' @ '+node.get('host','?'),node['resource_gate'], '保留整机给扩大覆盖训练；该候卡控制器不占GPU',beijing(node.get('utc'))])
    return running, uncertain, waits


def render(snapshot, now=None):
    now = time.time() if now is None else now
    running, uncertain, waits = [], [], []
    batch_running, batch_uncertain, batch_waits = coverage_rows(snapshot, now)
    running.extend(batch_running)
    uncertain.extend(batch_uncertain)
    waits.extend(batch_waits)
    ioq_running, ioq_uncertain, ioq_waits = ioq_eval_rows(snapshot, now)
    running.extend(ioq_running); uncertain.extend(ioq_uncertain); waits.extend(ioq_waits)
    eval_running, eval_uncertain, eval_waits = ioq_eval_rows(snapshot, now, group='coverage')
    running.extend(eval_running); uncertain.extend(eval_uncertain); waits.extend(eval_waits)
    closed_running, closed_uncertain, closed_waits = ioq_eval_rows(snapshot, now, group='closed_loop')
    running.extend(closed_running); uncertain.extend(closed_uncertain); waits.extend(closed_waits)
    probe_running, probe_uncertain, probe_waits = ioq_eval_rows(snapshot, now, group='selectivity')
    running.extend(probe_running); uncertain.extend(probe_uncertain); waits.extend(probe_waits)
    large_running, large_uncertain, large_waits = ioq_eval_rows(snapshot, now, group='scaleup50_reuse')
    running.extend(large_running); uncertain.extend(large_uncertain); waits.extend(large_waits)
    exec25_running, exec25_uncertain, exec25_waits = ioq_eval_rows(snapshot, now, group='exec25_oldscene')
    running.extend(exec25_running); uncertain.extend(exec25_uncertain); waits.extend(exec25_waits)
    core_running,core_uncertain,core_waits=ioq_eval_rows(snapshot,now,group='core_mainrest480')
    running.extend(core_running); uncertain.extend(core_uncertain); waits.extend(core_waits)
    x100_running,x100_uncertain,x100_waits=ioq_eval_rows(snapshot,now,group='scaleup50_x100')
    running.extend(x100_running); uncertain.extend(x100_uncertain); waits.extend(x100_waits)
    decline_running,decline_uncertain,decline_waits=ioq_eval_rows(snapshot,now,group='core_decline_repeats')
    running.extend(decline_running); uncertain.extend(decline_uncertain); waits.extend(decline_waits)
    repeat50_running,repeat50_uncertain,repeat50_waits=ioq_eval_rows(snapshot,now,group='hist50_decline_repeat')
    running.extend(repeat50_running); uncertain.extend(repeat50_uncertain); waits.extend(repeat50_waits)
    coverage = {}
    for host, native in snapshot.get('native', {}).items():
        fresh = age(native.get('observed_utc'), now) <= MAX_AGE and not native.get('connection_error')
        coverage[host] = ('任务文件读取成功' if fresh else '任务文件读取失败/过期') + '（最近成功 '+beijing(native.get('observed_utc'))+'）'
        for job in native.get('jobs', []):
            p = job.get('progress', {})
            if job.get('status') != 'RUNNING' or p.get('complete') is True:
                continue
            row = dict(host=host, gpu=str(job.get('gpu', '?')), name=experiment_label(job['name'], job.get('kind')),
                       workload='eval',
                       purpose=purpose(job['name'], job.get('kind')),
                       progress=f"{p.get('episodes', '?')}/{p.get('expected', '?')} 场",
                       started=beijing(job.get('started_utc')), eta=eta(job, now),
                       observed=beijing(native.get('observed_utc')))
            if fresh and job.get('runner_alive') is True:
                running.append(row)
            else:
                row['eta'] = '待恢复读取/核对进程'
                uncertain.append(row)
    fleet = snapshot.get('fleet', {})
    push = snapshot.get('push_recovery', {})
    if (push.get('phase') == 'RUNNING' and push.get('stage') == 'push_collect'
            and not push.get('exit_recorded') and age(push.get('utc'), now) <= MAX_AGE):
        running.append(dict(host='a100-2', gpu=push.get('gpus', '?'), name='扩大抓→推配对采集',
            workload='data', purpose='扩充私有动作反事实示范，与S四卡训练隔离', progress='按冻结计划采集，已有完整pair复用',
            started=beijing(push.get('started_utc')), eta='待实际pair进度', observed=beijing(push.get('utc'))))
    data_unknown_hosts = set()
    for host in ('a100-1', 'a100-2'):
        value = fleet.get('hosts', {}).get(host, {})
        fresh = value.get('status') == 'OK' and age(value.get('utc'), now) <= MAX_AGE
        if not fresh:
            data_unknown_hosts.add(host)
        active = value.get('current', {}).get('active_jobs', {})
        if active:
            cf = snapshot.get('cf', {})
            row = dict(host=host, gpu=','.join(sorted(active, key=int)), name='扩大16任务反事实数据采集',
                       workload='data',
                       purpose='为扩大FM/瓶颈匹配训练生成私有同起点反事实示范',
                       progress=f"全局候选完成 {cf.get('completed_candidates', '?')}/{cf.get('total', '?')}；本机 {len(active)} 个分片在跑",
                       started=beijing(min([v.get('utc', '') for v in active.values()])), eta='任务耗时不同，暂不外推',
                       observed=beijing(value.get('utc')))
            (running if fresh else uncertain).append(row)
    for label, current in snapshot.get('queues', {}).items():
        if retired_queue(current, current.get('retired', False)):
            continue
        if (legacy_queue_key(label, current) in retired_work().get('retired_queue_keys', [])
                and not current.get('verified_child_alive')):
            continue
        phase = current.get('phase', '')
        if current.get('new_dispatch_paused'):
            waits.append([label, '暂停新派工，给curveall训练让卡',
                '已运行作业自然结束；两条curveall训练完成后自动恢复', beijing(current.get('utc'))])
            continue
        if phase.startswith(('RUNNING', 'ADOPTING_')) and current.get('verified_child_alive'):
            root = Path(current['source']).parent
            job = current.get('job', phase.removeprefix('RUNNING_').removeprefix('ADOPTING_'))
            metrics_name = ('bottleneck_'+job if 'official_init' in str(root) else job)
            if metrics_name.endswith('_smoke50'):
                metrics_name = metrics_name.removesuffix('_smoke50')+'_s1_smoke50'
            value = read(root/'metrics'/metrics_name/'STEP.json')
            receipt = read(root/'jobs'/job/'STARTED.json')
            total = 50 if 'smoke50' in job else 1000 if job.endswith('s1') else 4000 if 'small_pilots' in str(root) else 9000
            finish = eta(dict(progress={'episodes':value.get('step'), 'expected':total},
                              started_utc=receipt.get('started_utc')), now)
            running.append(dict(host='a100-3', gpu=','.join(map(str,receipt.get('gpus',range(8)))), name=label+' / '+job,
                workload='train',
                purpose='比较细粒度指令跟随与原任务执行保持', progress=f"训练更新 {value.get('step', '?')}/{total} 步",
                started=beijing(receipt.get('started_utc')), eta=finish, observed=beijing(current.get('utc'))))
        elif phase.startswith('WAIT_'):
            waits.append([label, phase, current.get('job', current.get('stage', '')), beijing(current.get('utc'))])
        elif phase.startswith(('RUNNING', 'ADOPTING_')) or phase == 'RECOVERABLE_CONTROLLER':
            uncertain.append(dict(host='a100-3', name=label, observed=beijing(current.get('utc')),
                                  eta='控制器 '+phase+'；训练子进程未核实'))
    remote = snapshot.get('native', {}).get('h20-4', {})
    shared_running, shared_uncertain, shared_waits = shared_queue_rows(remote, now, snapshot.get('paused_queues', []))
    running.extend(shared_running)
    uncertain.extend(shared_uncertain)
    waits.extend(shared_waits)
    for location, panel, hard in [('H20','hard',remote.get('hard_pool', {})),
            ('A100','hard',snapshot.get('a100_hard_pool', {})),('A100','bn42',snapshot.get('bn42_confirmation', {})),
            ('A100','continuation',snapshot.get('continuation_evaluation',{})),
            ('A100','blank',snapshot.get('blank_pcs',{})),('H20','blank',remote.get('blank_pcs',{})),
            ('H20','idle_blank',remote.get('idle_fill',{})),('H20','idle_blank',remote.get('idle_fill2',{}))]:
        for job in hard.get('jobs', []):
            row = dict(host=job['host'], gpu=str(job.get('gpu', '?')), name=job['name'], workload='eval',
                purpose=('bn42补测：一轮标准E0及E1，固定面板/噪声与P匹配' if panel=='bn42' else
                         'P补测hard三任务：与B0/bn42相同冻结场景及协议' if job['name'].startswith('hard3p_') else
                         'hard三任务：同批场景比较B0与瓶颈s42' if job['name'].startswith('hard3_') else
                         '旧hard作业收尾：同一任务模型绑定同机，固定同批场景'),
                progress=f"{job.get('progress', {}).get('episodes') or 0}/{job.get('progress', {}).get('expected') or 20} 场",
                started=beijing(job.get('started_utc')), eta='按实际进度更新', observed=beijing(job.get('utc')))
            transport_fresh = (age(snapshot.get('observed_utc'),now)<=MAX_AGE if location=='A100' else
                not remote.get('connection_error') and age(remote.get('observed_utc'), now)<=MAX_AGE)
            if panel=='blank':row['purpose']='支撑：P/C/S原指令与空指令的语言依赖；只用original/empty'
            if panel=='idle_blank':row['purpose']='原指令/空指令80场配对；同机ctrl42参照'
            if panel=='continuation':row['purpose']='支撑：bn42续训6000/9000的原执行与hard趋势'
            fresh = transport_fresh and age(job.get('utc'), now)<=MAX_AGE
            (running if fresh else uncertain).append(row)
        if hard.get('ready', {}).get('pending_jobs'):
            label = location+(' bn42补测 E0一轮＋E1' if panel=='bn42' else
                ' hard三任务 B0/瓶颈' if hard.get('focus', {}).get('enabled') else ' hard多机池')
            waits.append([label, '空卡即派工；四卡齐备优先训练',
                f"剩余 {hard['ready']['pending_jobs']} 项；任务内对照同机；未完成的专家标定另列",
                beijing(hard['ready'].get('utc'))])
    local_running, local_uncertain, local_waits = shared_queue_rows(
        dict(observed_utc=snapshot.get('observed_utc'), pilots=snapshot.get('a100_pilots', [])), now)
    running.extend(local_running)
    uncertain.extend(local_uncertain)
    waits.extend(local_waits)
    backfill_seen=set()
    for node in remote.get('scene_backfill',[]):
        for name,job in node.get('jobs',{}).items():
            if job.get('status')!='RUNNING' or job.get('host')!=node.get('host') or name in backfill_seen:continue
            backfill_seen.add(name)
            row=dict(host=job['host'],gpu=str(job.get('gpu','?')),name='评测场景 / '+name,workload='data',
                purpose='新增8任务/连续换手6任务的专家场景，回传A100供主线模型评测',
                progress=f"专家成功场景 {job.get('accepted',0)}/20；拒绝 {job.get('rejected',0)}",
                started='H20空卡补位',eta='完成即校验回传',observed=beijing(node.get('utc')))
            (running if age(node.get('utc'),now)<=MAX_AGE else uncertain).append(row)
    unseen=snapshot.get('unseen_e0',{})
    seen_jobs=set()
    for node in unseen.get('nodes',[]):
        cohort_label='新增8任务' if node.get('cohort')=='added8' else 'CF-unseen8'
        for name,job in node.get('jobs',{}).items():
            if job.get('status')!='RUNNING' or job.get('host')!=node.get('host') or name in seen_jobs:continue
            seen_jobs.add(name)
            if name.startswith('scene_'):
                task=name.removeprefix('scene_');p=unseen.get('progress',{}).get('tasks',{}).get(task,{})
                progress=f"专家成功场景 {p.get('accepted',0)}/20；拒绝 {p.get('rejected',0)}"
                label=cohort_label+' / 场景 '+task
            elif name.startswith('feasibility_'):
                progress='按相同专家缓存核实可行性';label=cohort_label+' / 专家反事实 '+name.removeprefix('feasibility_')
            else:
                p=job.get('summary') or {};progress=f"{p.get('episodes',0)}/{p.get('expected',20)} 场"
                label=cohort_label+' / '+name.removeprefix('unseen1106_')
            row=dict(host=job.get('host'),gpu=str(job.get('gpu')),name=label,workload='data' if name.startswith('scene_') else 'eval',
                purpose=('新增CF任务对旧模型也是未见CF任务；B0/P/瓶颈迁移比较' if node.get('cohort')=='added8' else '头号证据：未教过换命令的8任务上，B0/P/瓶颈的指令跟随迁移'),progress=progress,
                started='新冻结评测种子610000000+',eta='按任务完成自动接模型评测',observed=beijing(node.get('utc')))
            (running if age(node.get('utc'),now)<=MAX_AGE else uncertain).append(row)
    pcont=snapshot.get('p_continuation',{})
    if pcont:
        if pcont.get('phase')=='RUNNING_P4000_TO9000':
            row=dict(host=pcont.get('host'),gpu=','.join(map(str,pcont.get('gpus',[]))),name='P普通结构续训 / 4000→9000',workload='train',
                purpose='同数据同步数对照：区分训练更充分与瓶颈结构收益',progress=f"{pcont.get('step',4000)}/9000更新",started='完整参数/优化器/EMA恢复',eta='开始更新后按实测速度估计',observed=beijing(pcont.get('utc')))
            (running if age(pcont.get('utc'),now)<=MAX_AGE else uncertain).append(row)
        elif pcont.get('phase','').startswith('WAIT_'):
            waits.append(['P普通结构4000→9000',pcont['phase'],'A100-2四张真空卡；已保留空卡文件锁 '+str(pcont.get('reserved_idle_gpus',[])),beijing(pcont.get('utc'))])
    for node in snapshot.get('p_benchmarks',[]):
        if node.get('phase')=='WAIT_P9000_TRAINING':
            waits.append(['P9000同步数基准','WAIT_P9000_TRAINING','完成后自动接E0/E1/hard/CF-unseen/连续换手；复用4000结果',beijing(node.get('utc'))])
        for name,job in node.get('jobs',{}).items():
            if job.get('status')!='RUNNING':continue
            ss=job.get('summary') or {}
            if '_variant_' in name and not ss.get('complete'):
                definitions=read(E/'validation/p_continue_20261107/MANIFEST.json').get('jobs',[])
                definition=next((j for j in definitions if j['name']==name),{})
                if definition.get('summary'):
                    heartbeat=read(Path(definition['summary']).parent/'heartbeat.json')
                    if heartbeat:ss=dict(ss,cases=heartbeat.get('completed',0),expected=40)
            eval_purpose=('扩大瓶颈hard三任务执行约束' if '_hard_' in name else '扩大瓶颈旧dev步骤跟随' if '_e0_' in name else '扩大瓶颈原执行约束：已有core160同场景') if name.startswith('expandedbn_') else 'P9000与瓶颈9000的同步数比较；现有冻结协议'
            if name.startswith('idle1108_blank_'):eval_purpose='原指令/空指令80场配对；同机ctrl42参照'
            if '_variant_' in name:eval_purpose='连续换手六任务：任务完成、指定手、两者满足分列'
            row=dict(host=node['host'],gpu=str(job.get('gpu')),name=name,workload='eval',purpose=eval_purpose,progress=f"{ss.get('episodes',ss.get('cases',0))}/{ss.get('expected','?')}场",started='模型就绪后自动开测',eta='按实际进度更新',observed=beijing(node.get('utc')))
            (running if age(node.get('utc'),now)<=MAX_AGE else uncertain).append(row)
    multi=snapshot.get('scale_multihost',{})
    for arm,assignment in multi.get('assignments',{}).items():
        state=multi.get('arms',{}).get(arm,{})
        phase=state.get('phase','')
        if assignment and phase.startswith(('RUNNING','ADOPTING')):
            metric=state.get('training_metrics',{})
            target=50 if 'smoke' in phase else 1000 if phase.endswith('_s1') else 9000
            step=metric.get('step')
            progress=(f"{phase} · {step}/{target}步" if step is not None else phase+' · 初始化/编译，尚无step记录')
            running.append(dict(host=assignment.get('host'),gpu='0,1,2,3,4,5,6,7',name='扩大训练 / '+arm,workload='train',
                purpose='342866帧相同数据：普通FM与完整瓶颈主比较',progress=progress,started=beijing(state.get('stage_started_utc',assignment.get('utc'))),eta='按实测速度更新',observed=beijing(state.get('utc'))))
        elif not assignment:
            waits.append(['扩大训练 / '+arm,'等待数据就绪的整机8张真空卡','两臂允许不同机器并行；不是等待用户批准',beijing(multi.get('utc'))])
        elif phase and phase!='ARM_COMPLETE':
            waits.append(['扩大训练 / '+arm+' @ '+assignment.get('host','?'),phase,'补齐规范共享盘输入后自动启动；实际训练状态另列',beijing(state.get('utc'))])
    transfer=snapshot.get('scale_data_transfer',{})
    if transfer.get('status')=='SENDING' and read(E/'transfers/scaleup_cf_20261106/READY.json').get('status') not in ['COMPLETE','ALL_FILES_VERIFIED']:
        waits.append(['扩大CF包→H20共享/data','压缩传输中',f"已校验 {transfer.get('verified_bytes',0)/1e9:.2f}/{transfer.get('total_bytes',1)/1e9:.2f} GB原始数据",beijing(transfer.get('utc'))])
    extra=snapshot.get('cf_extra26',{})
    extra_pack=bool(extra.get('bulk') and extra['bulk'].get('terminal',-1)>=extra['bulk'].get('expected',1))
    if extra_pack and not extra.get('ready'):
        waits.append(['CF26补采','打包失败待处理' if extra.get('failure') else '采集结束，CPU打包/收尾','原数据包不改，独立输出新包',beijing(extra.get('bulk',{}).get('utc'))])
    for node in extra.get('nodes',[]):
        if extra.get('ready') or extra_pack:continue
        host={'deepx-a100-40g-1':'a100-1','deepx-a100-40g-2':'a100-2'}.get(node.get('host'),node.get('host'))
        gpu=node.get('active_gpu_workers',[]);phase=node.get('phase','')
        occupied={int(g) for row in running if row.get('host')==host for g in str(row.get('gpu','')).split(',') if g.isdigit()}
        gpu=[g for g in gpu if g not in occupied]
        counts=extra.get('probe' if phase=='PROBE' else 'bulk',{})
        if gpu:
            row=dict(host=host,gpu=','.join(map(str,gpu)),name='剩余26任务CF补采 / '+phase,workload='data',
                purpose='23任务各50次新私有场景尝试，先5场反馈；8任务继续留出',
                progress=f"{counts.get('terminal',0)}/{counts.get('expected','?')} 场，专家成功CF {counts.get('positive_cf',0)} 条",
                started='独立新种子4500000+',eta='按首批实测更新',observed=beijing(node.get('utc')))
            (running if age(node.get('utc'),now)<=MAX_AGE else uncertain).append(row)
        else:
            waits.append([str(host)+' CF26补采','准备中/候卡（队列继续）' if node.get('active_gpu_workers') else node.get('status','待核实'),phase,beijing(node.get('utc'))])
    continuation=snapshot.get('bn42_continuation',{})
    current=continuation.get('current',{});supervisor=continuation.get('supervisor',{});step=continuation.get('step',{})
    if current and not continuation.get('exit'):
        fresh=age(supervisor.get('utc'),now)<=MAX_AGE and supervisor.get('status')=='ADOPTED_RUNNING'
        if step.get('step'):
            row=dict(host='a100-2',gpu='0,1,2,3',name='bn42续训 / 4000→9000',workload='train',purpose='检验训练步数不足；配方、优化器与EMA延续',progress=f"训练更新 {step['step']}/9000 步",started='4000步断点恢复',eta='按实际速度更新',observed=beijing(current.get('utc')))
            (running if fresh else uncertain).append(row)
        else:
            waits.append(['A100-2 GPU0–3 bn42续训','恢复初始化' if fresh else '待核实训练子进程','原9000步日程；数据加载/完整状态恢复，尚无新更新',beijing(current.get('utc'))])
    for kind, value in remote.get('campaigns', {}).items():
        phase = value.get('phase', '')
        if phase and phase not in ('COMPLETE', 'COMPLETE_WITH_ERRORS', 'FAILED'):
            allocated = any(row.get('component') == kind for row in remote.get('pool_requests', []))
            if not allocated:
                waits.append(['H20 '+('CF未见任务评测' if kind == 'early' else 'hard8随机化评测'),
                              '等空卡/高优先评测收尾（控制器RUNNING）' if phase == 'RUNNING' else phase,
                              value.get('stage', ''), beijing(value.get('utc'))])
    for value in remote.get('pool_requests', []):
        if value.get('phase') not in ('ALLOCATED', 'ADOPTING'):
            continue
        host = value.get('host_key')
        observed = fleet.get('hosts', {}).get(host, {})
        fresh = (not remote.get('connection_error') and age(remote.get('observed_utc'), now) <= MAX_AGE
                 and observed.get('status') == 'OK' and age(observed.get('utc'), now) <= MAX_AGE)
        if host == 'h20-4': fresh = fresh and value.get('owner_alive_on_h204') is True
        else:
            components = observed.get('current', {}).get('components', {})
            owners = [entry.get('owner', {}) for entry in components.values() if isinstance(entry, dict)]
            fresh = fresh and value.get('owner') in owners
        purpose_text = '生成私有专家评测场景' if value.get('scene') else '检验未见反事实任务泛化/随机化环境表现'
        name, progress_text = value.get('name'), value.get('phase')
        if str(name).startswith('feasible_'):
            p = value.get('progress', {})
            task = str(name).removeprefix('feasible_')
            names = {'shake_bottle': '摇瓶子', 'stack_blocks_three': '叠三块积木',
                     'stack_bowls_two': '叠两只碗'}
            name = '专家可行性检查 · '+names.get(task, task)
            purpose_text = '在冻结评测场景执行换手/换物体指令，生成专家可行性标签'
            if p.get('episodes') is not None:
                progress_text = f"已完成 {p['episodes']}/{p.get('expected', 20)} 场"
                if p.get('current_episode') is not None:
                    progress_text += f"；当前第{p['current_episode']+1}场"
                    if p.get('step') is not None:
                        progress_text += f"第{p['step']+1}步"
                if not p.get('runner_alive'):
                    fresh = False
            else:
                progress_text = '已分配GPU；等待专家进度读取'
        row = dict(host=host, gpu=str(value.get('gpu', '?')), name=name,
                   workload='data' if value.get('scene') else 'eval',
                   purpose=purpose_text, progress=progress_text, started=beijing(value.get('utc')),
                   eta='待场景/评测进度', observed=beijing(remote.get('observed_utc')))
        if value.get('scene') and not fresh:
            data_unknown_hosts.add(host)
        (running if fresh else uncertain).append(row)
    libero_root = E.parent/'20261116_pi05_libero_bottleneck'
    # Native trainer uses pbar.write rather than logging for Step metrics.
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location('libero_log_progress', libero_root/'monitor_progress.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.refresh()
    except Exception:
        pass
    ls = read(libero_root/'STATUS.json')
    phase = ls.get('status', '')
    if phase in ('SMOKE_RUNNING', 'TRAINING_RUNNING') and age(ls.get('utc'), now) <= MAX_AGE:
        pid = ls.get('trainer_pid')
        try:
            live = str(libero_root/'launch.py') in Path('/proc', str(pid), 'cmdline').read_bytes().decode()
        except OSError:
            live = False
        if live:
            step = read(libero_root/'STEP.json').get('step', 0)
            running.append(dict(host='a100-3', gpu='0,1,2,3,4,5,6,7', name='LIBERO 双路 · '+phase,
                workload='train' if step else 'train_init', purpose='官方base初始化；同官方数据配方，检验双路结构',
                progress=str(step)+('/50' if phase=='SMOKE_RUNNING' else '/30000'),
                started='见本轮日志', eta='待实测步速', observed=beijing(ls.get('utc'))))
    libero_eval = read(libero_root/'eval40x10/STATUS.json')
    eval_phase = libero_eval.get('status')
    title = 'LIBERO 标准评测 · 双路优先，随后官方 π0.5'
    if eval_phase in ('WAIT_TRAINING_COMPLETE', 'WAIT_EIGHT_FREE_A100'):
        why = ('等待双路训练写出最终 checkpoint' if eval_phase == 'WAIT_TRAINING_COMPLETE'
               else '训练已结束，等待 A100-3 八张卡释放')
        waits.append([title, why, '双路400场出公开分数对照，随后官方权重复测同400场', beijing(libero_eval.get('utc'))])
    elif eval_phase == 'RUNNING':
        done = libero_eval.get('completed', {})
        row = dict(host='a100-3', gpu='0,1,2,3,4,5,6,7', workload='eval', name=title,
                   purpose='同一批初始状态、同一执行协议比较标准任务成功率',
                   progress=f"双路 {done.get('bottleneck', 0)}/400，官方 {done.get('official', 0)}/400",
                   started='见评测回执', eta='按实际完成场景更新', observed=beijing(libero_eval.get('utc')))
        (running if age(libero_eval.get('utc'), now)<=MAX_AGE else uncertain).append(row)
    elif eval_phase == 'FAILED':
        waits.append([title, '评测中断', str(libero_eval.get('error', '见 eval40x10/STATUS.json')),
                      beijing(libero_eval.get('utc'))])
    plus = read(libero_root/'eval_plus/STATUS.json')
    if plus:
        stage = plus['status']
        stamp = plus.get('utc')
        done = plus.get('completed', {})
        plus_progress = f"双路 {done.get('bottleneck', 0)}/10030，官方 {done.get('official', 0)}/10030"
        title = 'LIBERO-Plus 零样本评测'
        if stage in ('STARTING_WORKERS', 'RUNNING'):
            workers = plus.get('worker_pids', {})
            row = dict(host='a100-3', gpu=','.join(map(str, sorted(workers))) or '—',
                       workload='eval', name=title, purpose='在相同扰动场景下比较双路和官方权重',
                       progress=('加载模型与仿真，' if stage == 'STARTING_WORKERS' else '') + plus_progress,
                       started=beijing(plus.get('stage_started_utc')),
                       eta=beijing(plus['stage_eta_utc']) if plus.get('stage_eta_utc') else '按逐场完成速度更新',
                       observed=beijing(stamp))
            (running if workers and age(stamp, now) <= MAX_AGE else uncertain).append(row)
        elif stage != 'COMPLETE':
            waits.append([title, stage, plus.get('error') or plus_progress, beijing(stamp)])
    wrist = read(E/'training/supplement_20261119/runtime/QUEUE_STATUS.json')
    if wrist:
        status, stage, stamp = wrist['status'], wrist['stage'], wrist['utc']
        title = '腕部视觉补充 · ' + stage
        if status == 'RUNNING':
            step = wrist.get('metrics', {}).get('step', 0)
            target = 50 if stage == 'T3_smoke' else 3000
            progress = f"{step}/{target} 步" if step else "初始化、首批数据与编译"
            if stage == 'T1_T2':
                progress = '固定观测恒等和腕部切片检查'
            estimated = eta(dict(started_utc=wrist['start_utc'], progress=dict(episodes=step, expected=target)), now) if step >= 100 else '等待实测步速'
            row = dict(host='a100-1', gpu=','.join(map(str, wrist['cards'])), name=title,
                       workload='诊断' if stage in ('T1_T2','T3_smoke') else 'train',
                       purpose='检验腕部图像能否改善双路的相对放置，对照使用同配方续训',
                       progress=progress, started=beijing(wrist['start_utc']), eta=estimated,
                       observed=beijing(stamp))
            (running if age(stamp, now) <= MAX_AGE else uncertain).append(row)
        elif status in ('FAILED','WAIT_FREE_GPU'):
            waits.append([title, status, wrist.get('error',''), beijing(stamp)])
    full_wrist = E/'training/supplement_20261119/full50_20261120'
    full_registered = (full_wrist/'REGISTRATION.json').is_file()
    wrist_progress = read(full_wrist/'PROGRESS.json') if full_registered else {}
    if full_registered and not wrist_progress.get('full_complete'):
        per_task = wrist_progress.get('completed_by_task', {})
        for path in sorted((full_wrist/'runtime').glob('*/STATUS.json')):
            receipt = read(path)
            stamp = receipt.get('utc')
            if receipt.get('status') in ('WAITING', 'ERROR'):
                why = '等待空卡或等待其它主机完成已领取任务'
                if receipt['status'] == 'ERROR':
                    why = (str(receipt.get('error') or '').strip() or '见调度器回执').splitlines()[-1]
                waits.append([receipt.get('host', path.parent.name)+' 腕部全量补评',
                              receipt['status'], why, beijing(stamp)])
            for worker in receipt.get('active', []):
                task = worker['task']
                row = dict(host=receipt['host'], gpu=str(worker['gpu']), workload='eval',
                           name='腕部双路 50×100 · '+task,
                           purpose='补齐其余 46 个任务，比较腕部与扩大普通及原双路',
                           progress=f"{per_task.get(task, 0)}/100 场",
                           started=beijing(worker.get('started_utc')), observed=beijing(stamp),
                           eta='随本任务逐场进度更新')
                (running if age(stamp, now) <= MAX_AGE else uncertain).append(row)
    # User-authorized inference batches, shared A100 receipts (2026-11-16).
    for area in ('bigdiff_rep1_20261116', 'sibling_swap_probe_20261116'):
        root = E/'validation'/area
        definitions = {j['name']: j for j in read(root/'ACTIVE_MANIFEST.json').get('jobs', [])}
        seen = set()
        for nodepath in (root/'nodes').glob('*/CURRENT.json'):
            node = read(nodepath)
            for name, state in node.get('jobs', {}).items():
                if name in seen or state.get('host') != node.get('host') or state.get('status') != 'RUNNING':
                    continue
                if read(root/'jobs'/name/'TERMINAL.json'):
                    continue
                seen.add(name); job = definitions.get(name, {})
                summary = read(job.get('summary', '/nonexistent'))
                kind = job.get('kind', 'eval')
                if kind == 'collect':
                    progress = read(root/'inputs'/job['task']/'PROGRESS.json')
                    count = progress.get('finished', 0); total = 30
                    title = '指令互换观测回放 · '+job['task']
                    why = '提取同场景专家轨迹0/25/50%观测；五模型共用'
                elif kind == 'probe':
                    progress = read(root/'results'/job['model']/'PROGRESS.json')
                    count = progress.get('done', 0); total = 900
                    title = '姊妹指令互换 · '+job['model']
                    why = '同观测同噪声的指令敏感度，对照换噪声差异'
                else:
                    count = summary.get('episodes', 0); total = 100
                    title = '大差异rep1 · '+job.get('model', '')+' · '+job.get('task', '')
                    why = '涨跌任务对称复测；保留原轮，整理同噪声正反案例'
                row = dict(host=node['host'], gpu=str(state.get('gpu', '?')), name=title,
                    workload='data' if kind=='collect' else 'offline_probe' if kind=='probe' else 'eval',
                    purpose=why, progress=f'{count}/{total}', started='见运行回执', eta='待实测速度',
                    observed=beijing(node.get('utc')))
                (running if age(node.get('utc'), now)<=MAX_AGE else uncertain).append(row)
    diagroot = E/'validation/interface_diagnosis_20261117'
    dh = read(diagroot/'HEARTBEAT.json')
    ds = dh.get('pipeline', {})
    if ds.get('status') == 'RUNNING':
        stage = ds.get('stage', '')
        if stage.startswith('labels_'):
            dp = read(diagroot/'inputs'/stage.removeprefix('labels_')/'PROGRESS.json')
            count = str(dp.get('ready', 0))+'/30 场，错误 '+str(dp.get('errors', 0))
        elif stage.startswith('features_'):
            dp = read(diagroot/'features'/stage.removeprefix('features_')/'PROGRESS.json')
            count = str(dp.get('rows', 0))+'/360 观测'
        else:
            count = 'CPU线性解码'
        row = dict(host=ds.get('host', 'a100-2'),gpu=str(ds.get('gpu', 'CPU')),name='接口诊断 · '+stage,
                   workload='data' if stage.startswith('labels_') else 'offline_probe',
                   purpose='检验物体信息在线性读取下是否丢失；冻结策略、不训练模型',progress=count,
                   started=beijing(ds.get('utc')),eta='待实测',observed=beijing(dh.get('utc')))
        (running if age(dh.get('utc'),now)<=MAX_AGE and dh.get('child_alive') else uncertain).append(row)
    sm = dh.get('smoke', {})
    if sm.get('status') == 'RUNNING':
        row = dict(host=ds.get('host','a100-2'),gpu=str(sm.get('gpu','?')),name='接口探针提取小试 · '+sm.get('model',''),
                   workload='offline_probe',purpose='首场3帧检查特征维度与输出；不更新策略',progress='初始化/3帧',
                   started=beijing(sm.get('utc')),eta='待实测',observed=beijing(dh.get('utc')))
        (running if age(dh.get('utc'),now)<=MAX_AGE and dh.get('smoke_alive') else uncertain).append(row)
    semantic_root = E/'validation/semantic_step_gate_20261118'
    semantic = read(semantic_root/'STATUS.json')
    retired_dispatch = read(semantic_root/'LEGACY_DRAIN.json').get('stopped_idle_dispatch')
    semantic_labels = {'reorder': '改顺序', 'reorder_rgb_directional_v1': '改顺序（明确左右方向）', 'goalstep': '整任务＋当前步骤', 'taskcmd': '仅整任务指令'}
    for name, pid in semantic.get('running', {}).items():
        condition, model, task = name.split('/')
        cell = semantic_root/'runs'/condition/model/task
        start = read(cell/'STARTED.json')
        if start.get('pid') != pid or read(cell/'COMPLETE.json').get('complete'):
            continue
        episodes = read(cell/'JOB.json').get('episodes', [])
        count = sum(1 for _ in (cell/'episodes'/task).glob('episode*/result.json'))
        if condition == 'taskcmd' and episodes:
            count += 50-len(episodes)
        row = dict(host=start['host'], gpu=str(start['gpu']), workload='eval',
                   name='语义步骤切换 · '+semantic_labels[condition]+' · '+model+' · '+task,
                   purpose='核对新指令下的连续执行与整任务成功', progress=f'{count}/50',
                   started=beijing(start['utc']), eta='按实际完成场景更新', observed=beijing(semantic.get('utc')))
        (running if age(semantic.get('utc'), now)<=MAX_AGE else uncertain).append(row)
    bell = read(semantic_root/'BELL_EXPERT_ACCEPTANCE.json')
    if bell.get('status') == 'RUNNING':
        row = dict(host=bell.get('hostname') or bell.get('host') or '见验收回执',
                   gpu=str(bell.get('gpu','?')), workload='eval', name='按铃专家回放',
                   purpose='按铃两模型开跑前核对 hover → press → raise 与官方成功',
                   progress=f"{bell['passed']}/{bell['required']} 通过，已测 {bell['attempted']} 场",
                   started='见验收回执', eta='待首批实测', observed=beijing(bell.get('utc')))
        (running if age(bell.get('utc'), now)<=MAX_AGE else uncertain).append(row)
    elif bell.get('status') in ('WAIT_GPU', 'FAIL'):
        failed = bell['status'] == 'FAIL'
        waits.append(['按铃专家回放' if not failed else '按铃两个模型单元',
                      '等待专家回放用卡' if not failed else '专家验收未通过，已停止这两格',
                      '普通和双路共用10场验收，其他任务继续', beijing(bell.get('utc'))])
    replay = read(semantic_root/'OFFLINE_REPLAY_STATUS.json')
    if replay.get('status') == 'RUNNING':
        verified = list((semantic_root/'offline_replay').rglob('*.json'))
        latest = max((path.stat().st_mtime for path in verified), default=0)
        last_result = dt.datetime.fromtimestamp(latest, dt.timezone.utc).isoformat()
        stamp = min((last_result, replay.get('utc')), key=lambda value: age(value, now))
        row = dict(host=replay['host'], gpu=str(replay['gpu']), workload='offline_probe', name='旧轨迹接触回放',
                   purpose='用已保存动作和场景复核旧切换器的卡步', progress=f'{len(verified)} 场已写回放记录',
                   started='见回放运行回执', eta='按实际回放更新', observed=beijing(stamp))
        (running if age(stamp, now)<=MAX_AGE else uncertain).append(row)
    for area, label in [('stepcmd_closedloop_20261117','分步命令闭环1500'),('reorder_closedloop_20261117','改顺序闭环最多750')]:
        cr = E/'validation'/area
        cs = read(cr/'STATUS.json')
        if retired_dispatch and cs.get('pid') == retired_dispatch and not cs.get('running'):
            continue
        if cs.get('status') in ['WAIT_PRIOR_1500','WAIT_PRIMARY_STEPCMD','WAIT_REORDER']:
            waits.append([label, cs.get('status')+'（不占卡）', '普通/双路步骤优先→改顺序→B0步骤→整任务余量', beijing(cs.get('utc'))])
        for name, pid in cs.get('running', {}).items():
            start = read(cr/'nodes'/cs.get('host','')/(name+'.STARTED.json'))
            if start.get('pid') != pid:
                start = next((read(f) for f in (cr/'nodes'/cs.get('host','')).glob(name+'.*.STARTED.json') if read(f).get('pid')==pid), {})
            if start.get('pid') != pid: continue
            if start.get('kind') == 'expert':
                suffix = ('GATE_REPLAN10.json' if cs.get('stage')=='replan_validation' else 'GATE_LATCH.json') if area.startswith('stepcmd') else 'FEASIBILITY.json'
                count = len(list((cr/'experts'/name).glob('episode*/'+suffix)))
                progress = str(count)+('/10 专家重规划复验' if suffix=='GATE_REPLAN10.json' else '/50 专家场景')
            else:
                model, task = name.split('__',1)
                progress_data = read(cr/read(cr/'ACTIVE_RUNS.json').get('directory','runs')/model/task/'STATUS.json')
                progress = progress_data.get('condition','加载模型')+' '+str(progress_data.get('completed',0))+'/50'
            row = dict(host=cs.get('host','a100-2'),gpu=str(start.get('gpu','?')),name=label+' · '+name,
                workload='data' if start.get('kind')=='expert' else 'eval',purpose='验证步骤切换和连续命令执行；仅推理不训练',
                progress=progress,started=beijing(start.get('utc')),eta='按实际完成场景更新',observed=beijing(cs.get('utc')))
            (running if age(cs.get('utc'),now)<=MAX_AGE else uncertain).append(row)
    judgment = E/'validation/adaptive_horizon_judgment_20261124'
    judgment_report = read(judgment/'REPORT.json')
    pilot = E/'training/relation_cf_20261124'
    pilot_stage = read(pilot/'runtime/PIPELINE.json')
    if judgment_report and not judgment_report.get('complete'):
        for receipt in sorted((judgment/'dispatch').glob('a100-*/STATUS.json')):
            machine = receipt.parent.name
            status = read(receipt)
            for item in status.get('active', []):
                task, interval = item['job'].split('__')
                lo, hi = map(int, interval.split('_'))
                episodes = judgment/'results/episodes'/task
                finished = sum((episodes/f'episode{i:03d}/result.json').is_file() for i in range(lo,hi+1))
                row = dict(host=machine, gpu=str(item['gpu']), name=f'双路固定执行25步 · {task} {interval}',
                           purpose='和固定50步比较，检验执行长度对同场景成功率的影响',
                           workload='eval', progress=f'{finished}/{hi-lo+1} 场',
                           started=beijing(read(receipt.parent/'STARTED.json').get('utc')),
                           eta='待实测速率', observed=beijing(status.get('utc')))
                (running if age(status.get('utc'),now) <= MAX_AGE else uncertain).append(row)
    stage = pilot_stage.get('phase')
    if stage and stage != 'COMPLETE':
        completed = sum(1 for _ in (pilot/'runtime/raw').glob('seed*/result.json'))
        detail = {'WAIT_PRIORITY_JUDGMENT':'前置判定 1200 场齐后开始专家采集',
                  'STOPPED_DATA_GATE':'已停在数据门槛，详见 DATA_GATE.json',
                  'TECHNICAL_ERROR':pilot_stage.get('error', '详见 PIPELINE.json')}.get(stage, f'已有 {completed}/150 场专家回执')
        waits.append(['空间关系反事实示范', stage, detail, beijing(pilot_stage.get('utc'))])
    training_count = sum(row.get('workload') == 'train' for row in running)
    initializing_count = sum(row.get('workload') == 'train_init' for row in running)
    eval_count = sum(row.get('workload') == 'eval' for row in running)
    probe_count = sum(row.get('workload') == 'offline_probe' for row in running)
    data_cards = {(row['host'], gpu) for row in running if row.get('workload') == 'data'
                  for gpu in row['gpu'].split(',') if gpu.isdigit()}
    data_summary = (f'数据采集已确认 {len(data_cards)} 张GPU；'
                    + '、'.join(sorted(data_unknown_hosts))+' 的采集状态待确认'
                    if data_unknown_hosts else f'数据采集使用 {len(data_cards)} 张GPU')
    lines = ['# 当前运行任务', '',
             f"更新时间：**{dt.datetime.fromtimestamp(now, BEIJING).strftime('%Y-%m-%d %H:%M:%S')}（北京）**。每5分钟自动刷新。",
             '', f'已确认：**训练更新 {training_count} 项，训练初始化 {initializing_count} 项，评测 {eval_count} 项，离线推理 {probe_count} 项；{data_summary}**。未核实项不计，不能据此判断采集已停止。',
             '', '这里只记录当前工作、目的和进度；不汇总历史成功率。完成的任务自动移出。', '',
             '## 正在运行的实验', '',
             '| 机器 / GPU | 实验 | 要回答的问题或目的 | 当前进度 | 开始（北京） | 预计结束（北京） | 最近确认 |',
             '|---|---|---|---|---|---|---|']
    freeze = read(E/'eval/experiment_freeze_20261111/FREEZE.json')
    if freeze.get('status') == 'EXPERIMENTS_FROZEN_BY_USER':
        if freeze.get('x100_authorized_marker'):
            lines[5:5] = ['', '**当前安排**：core独立复核优先，五模型各480场；50任务×100已获新授权，扩大plain/瓶颈各5000场用空出的卡续跑。旧×20队列保持暂停并复用完整结果；不新训练。']
        elif freeze.get('core_mainrest_authorized_marker'):
            lines[5:5] = ['', '**当前安排**：原core场景池ep40–99独立复核，五模型各480场。旧场景execute25已完成，结果保留；execute50及50×100保持暂停，不新训练。']
        elif freeze.get('historical50_status') == 'PAUSED_BY_USER':
            lines[5:5] = ['', '**当前安排**：50任务 execute50 已按用户要求暂停（PAUSED_BY_USER），已有结果保留，不计待派工作业。优先旧场景 execute25 诊断：B0、扩大plain、扩大瓶颈各160场，共480场；×100等待诊断结果后的决定，尚未开测。其余冻结条款不变。']
        else:
            lines[5:5] = ['', '**实验已冻结**：仅nocf四面板、50任务×20和已运行参照收尾；不加训练/seed/结构。50任务截止北京时间11月13日12:00，之后回填数字和写论文。']
    libero_plan = read(E.parent/'20261116_pi05_libero_bottleneck/STATUS.json')
    if libero_plan:
        lines = [line for line in lines if not line.startswith('**当前安排**') and not line.startswith('**实验已冻结**')]
        protocol = '分步命令闭环与改序评测'
        if semantic:
            protocol = '普通、双路优先评四个任务的整任务指令加当前步骤（400 场）'
            bell_gate = read(E/'validation/semantic_step_gate_20261118/BELL_EXPERT_ACCEPTANCE.json')
            if bell_gate.get('status') in ('FAIL', 'ERROR'):
                protocol += '，按铃两格已排除'
            else:
                protocol += '，按铃另 100 场须通过专家验收'
            protocol += '，随后两模型跑叠块和 RGB 改序，原任务指令余量最后补'
        libero_progress = 'LIBERO 当前状态为 '+str(eval_phase or libero_plan.get('status', '待确认'))
        if eval_phase == 'COMPLETE':
            totals = libero_eval['completed']
            libero_progress = f"标准 LIBERO 已完成，双路 {totals['bottleneck']}/400 场、官方 {totals['official']}/400 场"
        if plus:
            libero_progress += f"。LIBERO-Plus {plus['status']}，{plus_progress}"
        lines[5:5] = ['', '**当前安排**　RoboTwin '+protocol+'。'+libero_progress+'。']
    if full_registered and not wrist_progress.get('full_complete'):
        lines = [line for line in lines if not line.startswith(('**当前安排**', '**实验已冻结**'))]
        new_episodes = wrist_progress.get('new_episodes', 0)
        lines[5:5] = ['', f'**当前安排**　腕部双路 clean 50×100 补评。复用 400 场，新补 {new_episodes}/4600 场，沿用主表 execute50、r0。']
    if stage and stage not in ('COMPLETE', 'STOPPED_DATA_GATE', 'TECHNICAL_ERROR'):
        lines = [line for line in lines if not line.startswith(('**当前安排**', '**实验已冻结**'))]
        lines[5:5] = ['', '**当前安排**　先完成双路固定执行长度判定，再采集 150 场同场景空间关系配对示范；数据验收通过后自动续训。']
    for row in sorted(running, key=lambda x:(str(x['host']), x['gpu'], x['name'])):
        lines.append('| '+' | '.join(esc(v) for v in [row['host']+' / '+row['gpu'], row['name'], row['purpose'],
            row['progress'], row['started'], row['eta'], row['observed']])+' |')
    if not running:
        lines.append('| — | 当前没有核实到正在运行的实验 | — | — | — | — | — |')
    if phase.startswith(('FETCHING_', 'PREPARING_', 'DATA_', 'CHECKING_', 'WAITING_', 'CONFIGURATION_', 'FAILED_', 'QUEUE_FAILED')):
        src = read(libero_root/'DATA_SOURCE.json')
        files = src.get('files', [])
        completed = 0; done_bytes = 0
        for item in files:
            try:
                size = (libero_root/'data/physical-intelligence/libero'/item['path']).stat().st_size
                if size == item.get('size'):
                    completed += 1; done_bytes += size
            except OSError:
                pass
        total_bytes = sum(item.get('size', 0) or 0 for item in files)
        lines += ['', '## LIBERO 训练准备（不占GPU）', '',
                  f'- 状态：{phase}；已完成文件 {completed}/{len(files)}，{done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB。',
                  '- 流程：官方LeRobot数据就绪 → 八卡50步冒烟 → 从base正式30000步。失败保留日志并停止该链，不启动旧实验。']
    if uncertain:
        lines += ['', '## 待读取确认', '', '以下不是已确认仍在运行的任务；连接失败或进程状态未核实。', '',
                  '| 机器 | 实验 | 最后确认 | 原因 |', '|---|---|---|---|']
        for row in uncertain:
            lines.append('| '+' | '.join(esc(v) for v in [row['host'],row['name'],row['observed'],row['eta']])+' |')
    if waits:
        lines += ['', '## 等待中的队列与阶段切换', '', '排队不代表GPU计算；已分配的阶段切换可能保留GPU，逐项注明。', '',
                  '| 项目 | 等待状态 | 下一阶段 | 心跳（北京） |', '|---|---|---|---|']
        for row in waits:
            lines.append('| '+' | '.join(esc(v) for v in row)+' |')
    download_rows = []
    for cluster, value in snapshot.get('downloads', {}).items():
        for name, model in value.get('models', {}).items():
            if name in snapshot.get('cancelled_downloads', {}).get(cluster, []):
                continue
            status = model.get('status', '')
            if status in ('COMPLETE', 'FAILED', '') or status.startswith(('CANCELLED', 'STOPPED')): continue
            observed_utc = model.get('observed_utc', value.get('utc'))
            if age(observed_utc, now) > MAX_AGE or (cluster == 'h20' and remote.get('connection_error')):
                status = '未确认；最后状态 '+status
            done, total = model.get('current_bytes'), model.get('current_total')
            progress = f'{done/1e9:.2f}/{total/1e9:.2f} GB（当前文件）' if isinstance(done,(int,float)) and isinstance(total,(int,float)) else status
            download_rows.append([cluster, name, status, progress, '公开模型对照准备；CPU/网络，不占GPU', beijing(observed_utc)])
    if download_rows:
        lines += ['', '## 正在进行的模型下载', '', '| 集群 | 模型 | 状态 | 进度 | 目的 | 心跳（北京） |', '|---|---|---|---|---|---|']
        for row in download_rows:lines.append('| '+' | '.join(esc(v) for v in row)+' |')
    lines += ['', '## 七台机器的读取状态', '', '| 机器 | 新作业时段（北京） | 空卡快照 | 最近探测（北京） | 读取状态 |', '|---|---|---|---|---|']
    for host in admission.HOSTS:
        value = fleet.get('hosts', {}).get(host, {})
        gpu = value.get('gpu', {})
        idle = gpu.get('idle_gpu_indices')
        sampled = gpu.get('utc') or value.get('utc')
        # Fleet validates the host and GPU/process sample before publishing OK.
        # Older snapshots need not contain a redundant full card list here.
        valid = (value.get('status') == 'OK' and isinstance(idle, list)
                 and gpu.get('validated') is not False and gpu.get('process_query_ok') is not False)
        fresh = valid and age(sampled, now) <= MAX_AGE and age(value.get('utc'), now) <= MAX_AGE
        mode = admission.decision(host_key=host).get('mode')
        text = 'GPU读取成功' if fresh else 'GPU快照过期，空卡未知' if valid else 'GPU读取未确认，空卡未知'
        if not valid and 'Agent handshake timeout' in value.get('stderr', ''):
            text = 'SSH 通道握手超时，空卡未知'
        if host in coverage:
            text += '；'+coverage[host]
        lines.append('| '+' | '.join(esc(v) for v in [host, '全天' if mode=='all_day' else '暂停新派工' if mode=='paused' else '22:00–08:00',
            (','.join(map(str,idle)) or '无') if fresh else '未知', beijing(sampled),text])+' |')
    lines += ['', '空卡仅指没有GPU计算进程且显存≤256MiB；低利用率不等于空闲。均速结束时间只作排期参考，后续任务复杂度可能改变耗时。', '',
              '历史记录：[实验总账](https://github.com/stbzwyd/fore-eae/blob/main/docs/RESULTS_LEDGER.md) · [运行与决策日志](https://github.com/stbzwyd/fore-eae/blob/main/docs/G4_PROGRESS.md)。', '',
              '生成器：`monitoring/task_running_20261105/dashboard.py`。本文件不是启动/停止任务的控制文件。', '']
    return '\n'.join(lines)


def once():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'render.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = collect()
        atomic(RUNTIME/'SNAPSHOT.json', value)
        from sync_fore_log import refresh, refresh_wrist
        try:
            refresh_wrist()
        except Exception as exc:
            print(f'Wrist result refresh failed: {exc}', file=sys.stderr, flush=True)
        atomic(BOARD, render(value))
        try:
            log_refresh = {'documents': refresh(update_wrist=False)}
        except Exception as exc:
            # Keep the operations board available if a report fails to publish.
            log_refresh = {'error': str(exc)}
            print(f'FORE document refresh failed: {exc}', file=sys.stderr, flush=True)
        old = read(RUNTIME/'REFRESH.json')
        receipt = dict(status='REFRESHED', utc=utc(), sequence=old.get('sequence', 0)+1,
                       path=str(BOARD), interval_seconds=INTERVAL, pid=os.getpid(),
                       remote_calls_per_refresh=1, gpu_jobs_started=0, fore_log=log_refresh)
        atomic(RUNTIME/'REFRESH.json', receipt)
        with (RUNTIME/'REFRESHES.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt)+'\n')
        return receipt


def supervise():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            began = time.monotonic()
            log = RUNTIME/'refresh.log'
            with log.open('a') as stream:
                process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__)), '--once'],
                    cwd=E, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                try: rc = process.wait(timeout=240)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill(); process.wait()
                    rc = 124
            atomic(RUNTIME/'SUPERVISOR.json', dict(status='WAIT_NEXT_REFRESH', utc=utc(),
                pid=os.getpid(), last_returncode=rc, interval_seconds=INTERVAL,
                next_refresh_beijing=(dt.datetime.now(BEIJING)+dt.timedelta(seconds=max(1,INTERVAL-(time.monotonic()-began)))).isoformat()))
            time.sleep(max(1, INTERVAL-(time.monotonic()-began)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.once: print(json.dumps(once()))
    else: supervise()
