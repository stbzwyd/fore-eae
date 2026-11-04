"""New scheduler entry; preserves the mature runner, state and GPU locks.

Reconcile ALL native jobs first, then filter only new allocations by the s43
phase gate. The keeper restarts this file, never the unprioritized old entry.
"""
import argparse
import fcntl
from pathlib import Path
import socket
import time

import controller_r2 as native
import s43_priority_20261104 as gate

_PHASE = {}
_DECISION = {}


def install():
    jobs_native = native.jobs_and_phase2
    reconcile_native = native.reconcile
    resources_native = native.resources

    def jobs_and_phase2():
        global _PHASE
        jobs, phase = jobs_native()
        _PHASE = phase
        # Independent list; never mutate REGISTRY or immutable job contents.
        return list(jobs), phase

    def reconcile(state, jobs):
        global _DECISION
        # Running lower-priority jobs continue, finish, and keep their reports.
        # Filtering before this point would lose adoption/recovery information.
        reconcile_native(state, jobs)
        decision = gate.inspect(jobs, state.get('jobs', {}))
        _DECISION = decision
        gate.publish(decision)
        state['s43_priority_gate'] = decision
        if not decision['allow_low_priority']:
            allowed = set(decision['eligible_names'])
            jobs[:] = [job for job in jobs if job['name'] in allowed]
            # An empty WAIT or finished E0 sublist must not terminate keeper.
            _PHASE['selection_complete'] = False

    def resources(state):
        if _DECISION.get('phase') in {'S43_E0', 'S43_E1'}:
            # Original controller grants other queues a 90-second head start.
            # This batch now has first allocation priority. The original lock,
            # <=256MB, and no-compute-process checks remain unchanged.
            since = state.setdefault('idle_since', {})
            for gpu in range(8): since[str(gpu)] = min(since.get(str(gpu), time.time()), time.time()-91)
        return resources_native(state)

    native.jobs_and_phase2 = jobs_and_phase2
    native.reconcile = reconcile
    native.resources = resources
    # native.supervise references its module __file__ when spawning children
    # and recording PID identity. Route both to this new entry atomically.
    native.__file__ = str(Path(__file__).resolve())


def prepare_keeper():
    """Reopen a terminal CPU controller state only while both locks are free."""
    native.WORK.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for name in ('keeper.lock', 'controller.lock'):
            handle = (native.WORK/name).open('a'); locks.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = native.read(native.WORK/'state.json')
        decision = gate.inspect(states=state.get('jobs', {}))
        gate.publish(decision)
        if state.get('phase') in ('COMPLETE', 'COMPLETE_WITH_FAILURES'):
            # New registered low-priority jobs may also have been appended
            # after the old terminal state, so reopen regardless of gate phase.
            archive = gate.SHARED/'validation/s43_priority_20261104'/f'prior_state_{time.time_ns()}.json'
            gate.atomic(archive, state)
            state.update(phase='WAIT_S43_PRIORITY', heartbeat_utc=native.now(), s43_priority_gate=decision)
            native.atomic(native.WORK/'state.json', state)
    finally:
        for handle in locks: handle.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true'); p.add_argument('--supervise', action='store_true')
    a = p.parse_args()
    if not (a.run or a.supervise):
        print('PLAN ONLY: H20-4, six s43 E0 terminal -> three E1 terminal -> other jobs; preserve active workers')
        return 0
    if socket.gethostname() != native.HOST: raise RuntimeError('H20-4 only')
    install()
    if a.supervise:
        prepare_keeper()
        return native.supervise()
    return native.run()


if __name__ == '__main__':
    raise SystemExit(main())
