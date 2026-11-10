"""Three CPU-only checks for the approved dispatch/final-report overlay."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

E = Path(__file__).resolve().parents[2]
OUT = E / 'validation/h202_fill_20261110'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    policy = load('check_new_priority', E / 'eval/coverage_20261109/dispatch_policy_20261110.py')
    gate = load('check_final_gate', E / 'eval/ioq_20261109/final_gate_20261110.py')
    protected = [E / 'validation/coverage_20261109/MANIFEST.json', E / 'validation/ioq_20261109/MANIFEST.json',
                 *sorted((E / 'validation/ioq_20261109/locked_descriptors').glob('*.json'))]
    before = {str(p): digest(p) for p in protected}
    checks = []
    jobs = [dict(name='curve4_20261109_bn_s42__core160_r0', group='A', model='curve4_20261109_bn_s42'),
            dict(name='curveall_20261109_plain_s42__core160_r0', group='A', model='curveall_20261109_plain_s42'),
            dict(name='ioq_added8', group='IOQ', model=gate.IOQ, panel='added8'),
            dict(name='curveall_bn_held8', group='A', model='curveall_20261109_bn_s42')]
    assert [policy.rank(j) for j in jobs] == [0, 5, 6, 7]  # R2/R1/held160/s43 inserted by the later closure decision.
    assert [j['name'] for j in sorted(reversed(jobs), key=policy.sort_key)] == [j['name'] for j in jobs]
    old_entries, old_phase = policy.entries, policy.phase
    policy.entries = lambda: iter([('ioq_20261109', None, jobs[2])])
    policy.phase = lambda d, j: ('PENDING', None)
    assert policy.higher_pending(jobs[3], 'a100-2') == ['ioq_added8']
    active = [dict(name='active0'), dict(name='active1')]
    policy.entries = lambda: iter([('ioq_20261109', None, jobs[2]), *[('ioq_20261109', None, j) for j in active]])
    policy.phase = lambda d, j: ('RUNNING', 'a100-2') if j in active else ('PENDING', None)
    assert policy.higher_pending(jobs[3], 'a100-2') == []  # IOQ's two local slots are already full.
    policy.entries, policy.phase = old_entries, old_phase
    checks.append('priority_0_1_2_3_and_work_conserving_when_ioq_two_local_slots_busy')

    def repeat(rep, arm_delta=0, push_delta=0):
        return dict(replicate=rep, panels={key: dict(status='COMPLETE', n=100,
            successes={'bn9000': 50, gate.IOQ: 50+delta})
            for key, delta in [('arm', arm_delta), ('grasp_push', push_delta)]})
    core = dict(complete=True, episodes=160, expected=160, successes=120)
    good = [repeat(0, 2), repeat(1)]
    assert gate.decide(good, core)['status'] == 'ADVANCE_FINAL_HELD8'
    assert gate.decide([repeat(0, 2), repeat(1, -2)], core)['status'] == 'NO_ADVANCE'
    assert gate.decide(good, dict(core, successes=119))['status'] == 'NO_ADVANCE'
    assert gate.decide([repeat(0, push_delta=1), repeat(1)], core)['status'] == 'ADVANCE_FINAL_HELD8'
    for reports, count in [(good[:1], 160), (good, 159)]:
        try:
            gate.decide(reports, dict(core, episodes=count))
        except ValueError:
            pass
        else:
            raise AssertionError('Incomplete development evidence must not pass')
    checks.append('both_noise_repeats_pooled_positive_arm_or_push_and_inclusive_core120_no_extra_threshold')

    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cpu_final_policy_', dir=OUT) as temporary:
        gate.F = Path(temporary)
        decision = gate.decide(good, core)
        gate.frozen(gate.F / 'DECISION.json', decision)
        final_jobs, descriptors = gate.build_final_jobs(decision, gate.sha(gate.F / 'DECISION.json'))
        assert len(final_jobs) == len(descriptors) == 16
        assert {d['replicate'] for d in descriptors.values()} == {0, 1}
        assert len({tuple(d['tasks']) for d in descriptors.values()}) == 8
        assert all(j['model'] == gate.IOQ and j['final_report_only'] and j['panel'] == 'held8' for j in final_jobs)
        gate.frozen(gate.F / 'FINAL_MANIFEST.json', {'jobs': final_jobs})
        for descriptor in descriptors.values():
            template = json.loads(Path(descriptor['template_source']).read_text())
            for key in ('tasks', 'episodes', 'replicate', 'scene_panel', 'expert_panel', 'scene_manifest_sha256', 'conditions'):
                assert descriptor.get(key) == template.get(key), key
            gate.validate_final_job(descriptor)
        bad = copy.deepcopy(next(iter(descriptors.values())))
        bad['checkpoint'] += '_different'
        try:
            gate.validate_final_job(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('An unlocked final report cannot switch checkpoint')
    assert before == {str(p): digest(p) for p in protected}
    checks.append('16_final_jobs_exact_frozen_panels_and_one_checkpoint_original_manifests_and8_locked_unchanged')
    result = dict(status='PASS', checks=checks, gpu_started=False, controllers_reloaded=False,
                  original_sha256=before, final_jobs_registered_by_test=0)
    (OUT / 'IOQ_FINAL_POLICY_CPU.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
