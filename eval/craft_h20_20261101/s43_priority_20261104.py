"""Shared finite phase gate for the approved nine-job s43 confirmation batch.

Only new GPU allocations are gated. Existing training and evaluation processes
are not stopped. Importing this module performs no I/O or process operations.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
BATCH = 'h20_bottleneck_s43_confirmation_20261104'
GROUPS = ('bns43_fm42', 'bns43_control42', 'bns43_control43')
E0 = tuple(f'bnsdev_20261104_{g}_e0_r{rep}' for rep in (0, 1) for g in GROUPS)
E1 = tuple(f'bnsdev_20261104_{g}_e1_r0' for g in GROUPS)
EXPECTED = E0 + E1
TERMINAL = {'COMPLETE', 'FAILED'}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def alive(owner):
    """PID plus process start ticks; never treats a reused PID as training."""
    try:
        fields = Path('/proc', str(owner['pid']), 'stat').read_text().rsplit(')', 1)[1].split()
        ticks = owner.get('start_ticks', owner.get('ticks'))
        return fields[0] != 'Z' and ticks is not None and int(fields[19]) == ticks
    except (OSError, KeyError, TypeError):
        return False


def trainer_alive(runtime):
    for path in runtime.glob('jobs/*/STARTED.json'):
        if alive(read(path).get('owner', {})):
            return True
    for path in runtime.glob('jobs/*/TRAINER_PID.json'):
        item = read(path)
        try:
            proc = Path('/proc', str(item['pid']))
            args = proc.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
            state = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()[0]
            if args == item['argv'] and state != 'Z':
                return True
        except (OSError, KeyError):
            pass
    return False


def decide(jobs, states, training, control_terminal, active_training=False):
    """Pure decision: six E0 terminal -> three E1 terminal -> all other jobs."""
    present = {j['name'] for j in jobs if j.get('batch_id') == BATCH}
    missing = [name for name in EXPECTED if name not in present]
    unfinished_e0 = [name for name in E0 if name not in present or states.get(name, {}).get('status') not in TERMINAL]
    unfinished_e1 = [name for name in E1 if name not in present or states.get(name, {}).get('status') not in TERMINAL]
    failed = [name for name in EXPECTED if states.get(name, {}).get('status') == 'FAILED']
    phase = training.get('phase', training.get('status'))
    # A completed native control overrides stale prior failure records. A live
    # trainer also wins over stale NEEDS_ATTENTION from an earlier attempt.
    failed_train = (phase in {'FAILED', 'NEEDS_ATTENTION'}
                    and control_terminal.get('status') != 'COMPLETE'
                    and not active_training)
    out = dict(batch_id=BATCH, expected=list(EXPECTED), missing_registration=missing,
               unfinished_e0=unfinished_e0, unfinished_e1=unfinished_e1,
               failed_eval_jobs=failed, training_phase=phase, active_training=active_training,
               terminal_includes_exhausted_technical_failures=True,
               allow_low_priority=False, eligible_names=[])
    if missing and failed_train:
        out.update(phase='BYPASS_TRAINING_FAILED', allow_low_priority=True,
                   reason='s43 training ended FAILED/NEEDS_ATTENTION with no live trainer; preserve failure and continue independent work')
    elif missing:
        out.update(phase='WAIT_S43_REGISTRATION', reason='No lower-priority GPU allocations before all nine jobs are registered')
    elif unfinished_e0:
        out.update(phase='S43_E0', eligible_names=list(E0), reason='Six E0 jobs must reach terminal status before any E1 or lower-priority allocation')
    elif unfinished_e1:
        out.update(phase='S43_E1', eligible_names=list(E1), reason='Three E1 jobs must reach terminal status before lower-priority allocation')
    else:
        out.update(phase='RELEASED_WITH_ERRORS' if failed else 'RELEASED', allow_low_priority=True,
                   reason='All nine s43 confirmation jobs reached terminal status')
    return out


def inspect(jobs=None, states=None, root=ROOT, shared=SHARED):
    evaluation = root/'eval/craft_h20_20261101'
    runtime = shared/'training/bottleneck_s43_20261104/runtime_h20'
    if jobs is None: jobs = read(evaluation/'REGISTRY.json').get('jobs', [])
    if states is None: states = read(evaluation/'runtime/state.json').get('jobs', {})
    current = read(runtime/'CURRENT.json')
    # CURRENT.owner is the CPU queue controller, not an active trainer. A
    # failed controller can remain alive while waiting for outside recovery.
    active = trainer_alive(runtime) or alive(current.get('child', {}))
    decision = decide(jobs, states, current, read(runtime/'jobs/control/TERMINAL.json'), active)
    decision['source_training_state'] = str(runtime/'CURRENT.json')
    return decision


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{time.time_ns()}.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def publish(decision, shared=SHARED):
    directory = shared/'validation/s43_priority_20261104'
    atomic(directory/'GATE.json', dict(utc=utc(), **decision))
    # Preserve phase/terminal transitions and any failed-training bypass rather
    # than silently losing the reason when a later inspection changes phase.
    key = hashlib.sha256(json.dumps(decision, sort_keys=True).encode()).hexdigest()[:20]
    event = directory/'events'/(key+'.json')
    if not event.exists(): atomic(event, dict(utc=utc(), **decision))
