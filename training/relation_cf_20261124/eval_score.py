"""Score only the registered comparison. Reuse frozen whole-task controls and held8 rows."""
import sys

from eval import CK, CTRL, E, NEW, OUT, STACK, TASKS, WRIST, outdir, read


def whole(task):
    def episodes(root, arm):
        rows = []
        for i in range(100):
            r = read(root/'episodes'/task/f'episode{i:03}/result.json')
            if not (r['complete'] and r['model'] == arm and r['checkpoint'] == str(CK[arm])
                    and r['episode'] == i and r['execute_steps'] == 50 and r['replicate'] == 0):
                raise ValueError(f'Unmatched historical row: {root} episode {i}')
            rows.append(r)
        return rows

    base = episodes(WRIST/'evaluation/whole'/CTRL/task, CTRL)
    rel = episodes(outdir('whole', NEW, task), NEW)
    paired = []
    for a, b in zip(rel, base):
        if any(a[k] != b[k] for k in ('task','episode','seed','language','noise_contract','scene_panel_sha256')):
            raise ValueError(f'Scene/noise mismatch in {task}/{a["episode"]}')
        paired.append(int(a['success']) - int(b['success']))
    import numpy as np
    bootstrap = np.random.default_rng(42).choice(paired, (5000, len(paired)), replace=True).mean(axis=1)*100
    return dict(episodes=100, relation=sum(r['success'] for r in rel), ctrl=sum(r['success'] for r in base),
                wins=paired.count(1), losses=paired.count(-1), delta_pp=sum(paired),
                paired_ci95_pp=np.quantile(bootstrap,[.025,.975]).tolist())


def reorder(root, *, arm=None):
    sys.path.insert(0, str(E/'validation/autochunk_release_20261123'))
    from analyze import read_episode
    from relation_geometry import geometry
    counts = dict(episodes=50, placement_entered=0, first_open=0, same_row=0, changed_success=0)
    seeds = []
    for i in range(50):
        directory = root/'episodes'/STACK/f'episode{i:03}'
        r = read(directory/'result.json')
        if (r['episode'] != i or r['replicate'] != 0 or r['execute_steps'] != 50
                or (arm and (r['model'],r['checkpoint']) != (arm,str(CK[arm])))):
            raise ValueError(f'Unexpected semantic rollout: {directory}')
        seeds.append(r['seed'])
        record = read_episode(directory)
        counts['placement_entered'] += record['placement_entered']
        counts['changed_success'] += bool(r['semantic']['changed_sequence_success'])
        opened = record.get('first_open')
        if opened:
            counts['first_open'] += 1
            index = opened['action']
            point = read(directory/'step_state_trace.json')['trace'][index-1]
            if point['commands'] != index:
                raise ValueError(f'Incorrect action index in {directory}')
            g = geometry(point)
            counts['same_row'] += abs(g['dz_cm']) <= 1.5 and g['xy_cm'] >= 3 and abs(g['dy_cm']) < 2.5
    return counts, seeds


def held8():
    sys.path.insert(0, str(WRIST))
    import G3
    contract, report, full = G3.reference()
    # The archived scorer has a fixed internal slot named sup_s42. Map that
    # comparison slot to the new arm; expose the actual model names below.
    paths = {}
    for task in report['tasks']:
        paths['sup_s42', task] = outdir('held8', NEW, task)
        paths[CTRL, task] = WRIST/'evaluation/held8'/f'held8_{CTRL}_{task}_r0'
    raw = G3._score_paths(contract, report, full, paths)
    if 'macro' not in raw or raw['audit_issues']:
        raise ValueError(f"Incomplete held8 records: {raw.get('audit_issues', raw.get('pending'))}")
    old = read(WRIST/'evaluation/G3.json')
    if abs(raw['macro'][CTRL] - old['macro'][CTRL]) > 1e-10:
        raise ValueError('Archived held8 control score changed')
    panels = {}
    for name, entry in raw['panels'].items():
        counts = entry['successes_on_common']
        panels[name] = dict(n=entry['comparable_n'], relation=counts['sup_s42'], ctrl=counts[CTRL])
    return dict(panels=panels, macro_relation=raw['macro']['sup_s42'], macro_ctrl=raw['macro'][CTRL],
                macro_delta_pp=100*(raw['macro']['sup_s42'] - raw['macro'][CTRL]),
                frozen_rows_sha256=raw['frozen_rows_sha256'],
                note='Fixed historical held8 retention panel; stack_blocks_three now receives relation-CF training.')


def score():
    tasks = {t: whole(t) for t in TASKS}
    rel, newseeds = reorder(outdir('reorder', NEW, STACK), arm=NEW)
    ctrl, oldseeds = reorder(outdir('reorder', CTRL, STACK), arm=CTRL)
    if newseeds != oldseeds or len(set(newseeds)) != 50:
        raise ValueError('Changed stack reorder panel')
    if tasks[STACK]['ctrl'] != 24:
        raise ValueError('Historical stack whole-task control no longer matches 24/100')
    h = held8()
    primary = tasks[STACK]['delta_pp'] >= 10 or rel['same_row'] <= 10
    four = all(r['delta_pp'] >= -5 for r in tasks.values())
    three = all(tasks[t]['delta_pp'] >= -5 for t in TASKS if t != STACK)
    safe = h['macro_delta_pp'] >= -5 - 1e-9
    return dict(status='PASS' if primary and four and safe else 'FAIL', whole=tasks,
                reorder=dict(relation=rel, matched_ctrl=ctrl, historical_expanded_bn_same_row=19,
                             denominators='all 50 scenes; placement and first-open counts reported separately'),
                held8=h, gates=dict(stack_gain_10pp=tasks[STACK]['delta_pp'] >= 10,
                                    reorder_same_row_at_most_10=rel['same_row'] <= 10,
                                    primary_either=primary, latest_all_four_within_5pp=four,
                                    g4_other_three_within_5pp=three, held8_within_5pp=safe,
                                    g4_outcome='PASS' if primary and three and safe else 'FAIL'))
