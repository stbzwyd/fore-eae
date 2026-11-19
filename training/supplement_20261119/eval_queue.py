"""Run the frozen 12-task and held8 comparison after both final training receipts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from finite_dispatch import HERE, WORK, HOST, CARDS, PYTHON, acquire, common
from whole import load, eae_launch

OUT = HERE / 'evaluation'
ARMS = ('sup_s42', 'ctrl_s42')


def evaluate_cell(kind, task, arm, checkpoint):
    cell = OUT/'whole'/arm/task if kind=='whole' else OUT/'held8'/f'held8_{arm}_{task}_r0'
    summary = cell/('SUMMARY.json' if kind=='whole' else 'summary.json')
    expected = 100 if kind=='whole' else 20
    def finished():
        info = common.read(summary)
        return info.get('episodes')==expected and (info.get('status')=='COMPLETE' or info.get('complete') is True)
    if finished():
        return
    while True:
        snapshot = common.gpu_snapshot()
        for gpu in snapshot['idle_gpu_indices']:
            with ExitStack() as stack:
                try:
                    handles, _ = acquire(stack,[gpu])
                except BlockingIOError:
                    continue
                cell.mkdir(exist_ok=True,parents=True)
                fds = tuple(f.fileno() for f in handles)
                env = dict(eae_launch.clean_environment(),SCALE_EVAL_LOCK_FDS=','.join(map(str,fds)))
                cmd = [str(PYTHON),'-Bu',str(HERE/(kind+'.py')),'--gpu',str(gpu),'--arm',arm,'--task',task,
                       '--checkpoint',str(checkpoint),'--out',str(cell if kind=='whole' else OUT/'held8')]
                with (cell/'launcher.log').open('a') as log:
                    proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds)
                    common.atomic(cell/'RUNNING.json',dict(command=cmd,host=HOST,gpu=gpu,pid=proc.pid,utc=common.utc()))
                    if proc.wait()!=0 or not finished():
                        raise RuntimeError(f'{kind} {arm} {task}: see {log.name}')
                return
        time.sleep(10)


def phase(kind, tasks, checkpoints, arms=ARMS):
    with ThreadPoolExecutor(len(CARDS)) as executor:
        futures = [executor.submit(evaluate_cell,kind,task,arm,checkpoints[arm]) for task in tasks for arm in arms]
        for future in as_completed(futures):
            future.result()


def paired(tasks):
    sys.path.insert(0,str(HERE.parents[1]/'eval/scaleup50_x100_20261112'))
    from report import pair
    datasets = [{(task,ep):load(OUT/'whole'/arm/task/'episodes'/task/f'episode{ep:03d}'/'result.json')
                  for task in tasks for ep in range(100)} for arm in ARMS]
    return pair(*datasets,datasets[0].keys())


def run():
    if socket.gethostname()!=HOST:
        raise RuntimeError('Wrist evaluation belongs on A100-1')
    cfg=load(HERE/'EVAL_CONTRACT.json')
    checkpoints={}
    for arm in ARMS:
        receipt=load(WORK/arm/'PASSED.json')
        finished=load(Path(receipt['attempt'])/'FINISHED.json')
        ckpt=Path(finished['checkpoint'])
        if finished['status']!='PASS' or finished['steps']!=3000 or not (ckpt/'params/_METADATA').is_file():
            raise ValueError(f'Invalid checkpoint receipt for {arm}')
        checkpoints[arm]=ckpt
    g1=cfg['gates']['G1']
    status=lambda name,**more: common.atomic(OUT/'STATUS.json',dict(stage=name,host=HOST,utc=common.utc(),**more))
    status('G1',tasks=g1['tasks'])
    phase('whole',g1['tasks'],checkpoints)
    result=paired(g1['tasks'])
    result['passed']=result['a_successes']>=g1['minimum_sup_successes'] and result['a_successes']>result['b_successes']
    common.atomic(OUT/'G1.json',result)
    from eval_report import write
    if not result['passed']:
        status('STOPPED_AT_G1',G1=result)
        write(OUT)
        return
    more=[t for t in cfg['whole_task']['tasks'] if t not in g1['tasks']]
    status('REMAINING_12_TASKS',G1=result)
    phase('whole',more,checkpoints)
    g2=paired(cfg['gates']['G2']['tasks'])
    g2['passed']=g2['a_successes']>=cfg['gates']['G2']['minimum_sup_successes']
    common.atomic(OUT/'G2.json',g2)
    status('HELD8',G1=result,G2=g2)
    phase('held8',cfg['held8']['descriptors'],checkpoints)
    from G3 import score
    g3=score(OUT/'held8')
    common.atomic(OUT/'G3.json',g3)
    verdict = 'COMPLETE' if g3['status'] in ('PASS', 'FAIL') else 'REVIEW_HELD8_ROWS'
    status(verdict,G1=result,G2=g2,G3=g3,
           qualified_for_50x100=(result['passed'] and g2['passed'] and g3['status']=='PASS'))
    write(OUT)
    if result['passed'] and g2['passed'] and g3['status']=='PASS':
        source=load(cfg['whole_task']['source_contract'])
        tasks=list(source['panels'])
        if len(tasks)!=50 or not set(cfg['whole_task']['tasks'])<=set(tasks):
            raise ValueError('Full benchmark differs from registered historical 50 tasks')
        remaining=[t for t in tasks if t not in cfg['whole_task']['tasks']]
        status('FULL50',qualified_for_50x100=True,G1=result,G2=g2,G3=g3)
        phase('whole',remaining,checkpoints,arms=('sup_s42',))
        whole={t:load(OUT/'whole'/'sup_s42'/t/'SUMMARY.json') for t in tasks}
        common.atomic(OUT/'FULL50.json',dict(successes=sum(x['successes'] for x in whole.values()),
                                             episodes=sum(x['episodes'] for x in whole.values()),per_task=whole))
        status('FULL50_COMPLETE',qualified_for_50x100=True,G1=result,G2=g2,G3=g3)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'controller.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception:
            common.atomic(OUT/'ERROR.json',dict(utc=common.utc(),error=traceback.format_exc()))
            raise
