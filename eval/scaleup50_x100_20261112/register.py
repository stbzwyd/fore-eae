"""Register only the two existing expanded models; do not start controllers."""
from pathlib import Path
from protocol import AUTH, BASE, E, H, OLD, W, atomic, freeze, immutable_descriptor, read, sha, summarize


def main():
    old_manifest = read(OLD / 'MANIFEST.json')
    old_contract_path = Path(old_manifest['jobs'][0]['descriptor'])
    old_contract_path = Path(read(old_contract_path)['historical_contract'])
    old_contract = read(old_contract_path)
    contract_path = BASE / 'official_eval_contract.json'
    contract = read(contract_path)
    baseline = read(BASE / 'summary.json')
    assert baseline['complete'] and baseline['episodes'] == 5000 and baseline['successes'] == 3496
    assert old_contract['terminal_tasks'] == contract['terminal_tasks']
    fields = ('official_model_checkpoint', 'official_source_commit', 'config_name', 'repo_id',
              'action_horizon', 'execute_steps', 'denoise_steps', 'model_action_dim',
              'robot_action_dim', 'noise_contract', 'normalization', 'state_input',
              'camera_keys', 'policy_api', 'custom_padding_constraint', 'smoothing')
    for key in fields:
        assert old_contract[key] == contract[key], key
    for task in contract['terminal_tasks']:
        panel = contract['panels'][task]
        assert panel['scenes'][:20] == old_contract['panels'][task]['scenes']
        assert [s['episode'] for s in panel['scenes']] == list(range(100))
        assert sha(panel['path']) == panel['sha256']
    freeze(W / 'AUTHORIZATION.json', dict(marker=AUTH,
        user_request='我想在50个任务上跑完50*100，应该怎样才是对我们的最大化，然后挑good case，以及挑选几个任务提升大的任务',
        scope='Two existing expanded checkpoints, execute50 historical protocol; B0 3496/5000 reused; no training/models/seeds added',
        prior_review='Earlier automatic approval rejected x100 as outside the then-current core-only scope. This later explicit user request supplies new authorization.',
        old_queue='Old x20 stays paused. New queue reuses complete old first20 and computes only missing scenes.',
        activation='Registration is CPU-only. Root must whitelist and explicitly release dispatch.',
        priority='Core main_rest before x100; genuinely idle GPUs only; no new H20-3 work',
        deadline='Old x20 November13 deadline does not apply to this newly authorized x100; finite completion exits'))
    freeze(W / 'CONTRACT_CHECK.json', dict(status='PASS', fields_equal=list(fields), tasks=50,
        first20_exact_scene_seed_language_equal=True, full_contract=str(contract_path),
        full_contract_sha256=sha(contract_path), previous20_contract=str(old_contract_path),
        previous20_contract_sha256=sha(old_contract_path), baseline_successes=3496, baseline_episodes=5000))
    freeze(W / 'BASELINE_REUSE.json', dict(source=str(BASE / 'summary.json'), sha256=sha(BASE / 'summary.json'),
        checkpoint=contract['official_model_checkpoint'], episodes=5000, successes=3496,
        machine='Historical B0 execution batch; original row provenance retained', new_execution=False))
    taskplan = read(E / 'validation/scaleup_20261104/EVAL_PLAN.json')
    core8 = ['beat_block_hammer', 'blocks_ranking_size', 'click_alarmclock', 'click_bell',
             'handover_block', 'move_can_pot', 'move_pillbottle_pad', 'move_stapler_pad']
    groups = dict(core8=core8, additional_cf8=[t for t in taskplan['cf_train_tasks16'] if t not in core8],
                  no_cf34=[t for t in contract['terminal_tasks'] if t not in taskplan['cf_train_tasks16']],
                  bell_clock=['click_bell', 'click_alarmclock'])
    assert [len(groups[k]) for k in ('core8', 'additional_cf8', 'no_cf34')] == [8, 8, 34]
    freeze(W / 'GROUPS.json', groups)
    freeze(W / 'SELECTION_RULE.json', dict(status='FROZEN_BEFORE_CONFIRM80',
        rule='Top5 positive expanded_bn-minus-expanded_plain net wins on all50 first20; tie task lexicographic',
        discovery_episodes=list(range(20)), confirmation_episodes=list(range(20, 100)),
        stop_gpu_for_selection=False,
        report_guard='Do not read final80 outcome rows until all first20 complete and SCREENING_SELECTION frozen'))
    placement = read(OLD / 'PAIR_PLACEMENT_20261111.json').get('tasks', {})
    jobs = []
    for order, old_job in enumerate(old_manifest['jobs']):
        old_d = read(old_job['descriptor'])
        host = placement.get(old_job['task'], {}).get('assigned_host', old_job['assigned_host'])
        assert host in ('a100-1', 'a100-2', 'a100-3')
        cp = Path(old_job['checkpoint'])
        assert (cp / 'params/_METADATA').is_file() and (cp / 'assets').is_dir()
        for stage, episodes, priority in [('first20', list(range(20)), 8.5), ('confirm80', list(range(20, 100)), 8.6)]:
            name = 'hist100_' + old_job['model'] + '__' + old_job['task'] + '__' + stage
            out = W / 'results' / old_job['model'] / old_job['task'] / stage
            descriptor_path = W / 'descriptors' / (name + '.json')
            descriptor = dict(name=name, model=old_job['model'], task=old_job['task'], interface=old_d['interface'],
                checkpoint=str(cp), out=str(out), stage=stage, episodes=episodes,
                historical_contract=str(contract_path), historical_contract_sha256=sha(contract_path),
                scene_panel=contract['panels'][old_job['task']], noise_contract=contract['noise_contract'],
                execute_steps=50, denoise_steps=10, horizon=50, port_base=58300,
                coverage_group='HISTORICAL50_X100', coverage_panel=stage, assigned_host=host,
                reuse_first20=dict(out=old_d['out'], descriptor=old_job['descriptor'],
                    descriptor_sha256=sha(old_job['descriptor']), original_job=old_job['name']),
                purpose='Complete exact historical50x100 without rerunning old completed episodes; first20 discovery then frozen-task final80 confirmation')
            freeze(descriptor_path, descriptor)
            job = dict(name=name, model=descriptor['model'], task=descriptor['task'], stage=stage,
                group='HISTORICAL50_X100', panel=stage, checkpoint=str(cp),
                descriptor=str(descriptor_path), summary=str(out / 'summary.json'), assigned_host=host,
                requires_verified_return=False, priority=[priority, order], purpose=descriptor['purpose'],
                command=['/usr/bin/python3', '-B', str(H / 'launch_job.py'), '--job', str(descriptor_path), '--gpu', '{gpu}'])
            jobs.append(job)
    freeze(W / 'MANIFEST.json', dict(authorization=AUTH, status='REGISTERED_HELD', jobs=jobs,
        counts=dict(models=2, tasks=50, per_model=5000, jobs=200, final80_new=8000, previous20_max_reused=2000),
        all_models=['B0', 'expanded_plain', 'expanded_bn'], execute_steps=50,
        selection='Freeze Top5 positive bn-plain tasks only after every first20 paired task is complete. Never reselect from final80.',
        same_task_models_same_assigned_host=True, old_queue_remains_paused=True))
    for job in jobs:
        if job['stage'] != 'first20':
            continue
        summary = summarize(immutable_descriptor(job))
        terminal = W / 'jobs' / job['name'] / 'TERMINAL.json'
        if summary['complete'] and not terminal.exists():
            atomic(terminal, dict(status='COMPLETE', source='CPU_VALIDATED_OLD_FIRST20_REUSE',
                                  summary=str(Path(job['summary'])), gpu_started=False))
    if not (W / 'DISPATCH_RELEASE.json').exists():
        atomic(W / 'DISPATCH_RELEASE.json', dict(release=False, marker=AUTH, status='HELD_FOR_ROOT_WHITELIST'))
    freeze(W / 'WHITELIST_REQUEST.json', dict(marker=AUTH, allowed_new_job_names=[j['name'] for j in jobs],
        scope='New isolated queue only; old scaleup50_reuse queue stays paused', priority_after='CORE_MAINREST'))
    print('Registered 200 phase jobs; old first20 validated on CPU; no GPU launched.')


if __name__ == '__main__':
    main()
