"""Resume the same 800 seeds on A100-2, then prepare/push/pack for A100-3.

All old failures stay at their original paths. The shared CF nodes collect the
new attempt; this finite CPU keeper waits for valid completion, then acquires
idle A100-2 cards only for the existing push recipe. No model/seed changes.
"""
import argparse
import datetime
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

import queue_data as qd
import collect_cf_multihost as cf

HERE = Path(__file__).resolve().parent
HOME = HERE/'recovery_20261105_tmp'
MANIFEST = HOME/'TRAIN_DATA_MANIFEST.json'
RUNTIME = HOME/'runtime'
qd.RUNTIME = RUNTIME
qd.q.RUNTIME = RUNTIME
qd.MANIFEST = MANIFEST
original_check = qd.check_stage


def check_stage(label):
    if label == 'push_collect':
        result = qd.read(HOME/'push_data/COLLECTION_STATUS.json')
        return result.get('complete') is True, 'infrastructure_error: push collection incomplete'
    return original_check(label)


qd.check_stage = check_stage


def acquire():
    if not cf.admission.allow_new_work():
        return None
    handles, cards = [], []
    try:
        for gpu in range(8):
            h = cf.acquire_gpu(socket.gethostname(), gpu, {})
            if h is None:
                continue
            handles.append(h)
            cards.append(gpu)
        if not cf.admission.allow_new_work():
            for h in handles: h.close()
            return None
        return (cards, handles) if cards else None
    except BaseException:
        for h in handles: h.close()
        raise


def run():
    if socket.gethostname() != 'deepx-a100-40g-2':
        raise RuntimeError('Recovery continuation is scoped to idle A100-2')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if qd.read(RUNTIME/'CURRENT.json').get('phase') == 'DATA_READY': return
        qd.adopt()
        result_path = Path(qd.read(MANIFEST)['results_path'])/'COLLECTION_STATUS.json'
        while True:
            result = qd.read(result_path)
            if result.get('status') == 'TECHNICAL_FAILURES':
                raise RuntimeError('CF technical failures retained; not expert infeasibility: '+str(result_path))
            if result.get('complete') and not result.get('technical_errors', 0): break
            qd.q.state('WAIT_VALID_CF', manifest=str(MANIFEST), source=str(result_path))
            time.sleep(20)
        common = ['--manifest', str(MANIFEST)]
        qd.run_stage('push_prepare', [qd.PY, '-u', '-B', str(HERE/'push_pairs.py'), 'prepare', *common], [])
        allocation = None
        while allocation is None:
            allocation = acquire()
            if allocation is None:
                window = cf.admission.decision()
                qd.q.state('WAIT_A1002_IDLE_GPUS_FOR_PUSH' if window['allowed'] else 'WAIT_NIGHT_WINDOW',
                           admission=window)
                time.sleep(20)
        cards, handles = allocation
        try:
            qd.run_stage('push_collect', [qd.PY, '-u', '-B', str(HERE/'push_pairs.py'), 'collect',
                         '--gpus', ','.join(map(str, cards)), '--execute', *common], handles)
        finally:
            for h in handles: h.close()
        qd.run_stage('push_validate', [qd.PY, '-u', '-B', str(HERE/'push_pairs.py'), 'validate', *common], [])
        qd.run_stage('pack', [str(qd.SIM), '-u', '-B', str(HERE/'pack_cf.py'), '--execute', *common], [])
        ready = Path(qd.read(MANIFEST)['combined_cf_path'])/'DATA_READY.json'
        qd.q.state('DATA_READY', ready_receipt=str(ready), original_attempts_preserved=True)
        qd.progress(f'扩大数据技术恢复完成；同800固定场景，旧失败保留，A100-3现有训练队列可读取 {ready}。')


def supervise():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(4):
            if qd.read(RUNTIME/'CURRENT.json').get('phase') in ('DATA_READY', 'NEEDS_ATTENTION'): return
            with (RUNTIME/f'controller_{attempt}_{time.time_ns()}.log').open('x') as stream:
                p = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__)), '--run'],
                    cwd=qd.ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                born = time.time()
                while p.poll() is None:
                    qd.q.atomic(RUNTIME/'SUPERVISOR.json', dict(owner=qd.q.identity(os.getpid()),
                        child=qd.q.identity(p.pid), utc=qd.q.utc(), attempt=attempt))
                    current = qd.read(RUNTIME/'CURRENT.json')
                    stamp = datetime.datetime.fromisoformat(current['utc']).timestamp() if current.get('utc') else born
                    if time.time()-max(stamp, born) > 1200:
                        qd.progress('扩大数据恢复CPU心跳超过20分钟；重启CPU controller，收养原GPU worker。')
                        p.terminate()
                        p.wait(timeout=30)
                        break
                    time.sleep(20)
            if p.returncode == 0: return
        qd.q.state('NEEDS_ATTENTION', reason='Recovery CPU controller restart limit reached; GPU workers retained')
        qd.progress('扩大数据恢复controller连续退出，已保留全部作业记录。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--supervise', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.supervise: supervise()
    elif args.run:
        try: run()
        except Exception:
            error = traceback.format_exc()
            qd.q.state('NEEDS_ATTENTION', error=error)
            qd.progress('扩大数据技术恢复暂停，错误原件保留：\n```\n'+error+'\n```')
            raise
    else:
        print('PLAN: same-seed CF attempt on idle A100 pool -> A100-2 push -> CPU pack -> existing A100-3 training')
