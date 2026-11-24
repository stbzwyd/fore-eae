"""Summarize first open commands during green-on-blue placement in saved reorder rollouts."""

import json
from math import dist
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'semantic_step_gate_20261118/runs/reorder'
TASK = 'stack_blocks_three'
XY_LIMIT_M = 0.03


def load(path):
    return json.loads(path.read_text())


def read_episode(directory):
    saved = load(directory / 'step_state_trace.json')
    result = load(directory / 'result.json')
    events = {entry['step']: entry['commands'] for entry in saved['events']}
    frame, = saved['expert_steps'][6]['frames']
    assert (frame['verb'], frame['obj'], frame['target']) == ('place', 'block2', 'block3')
    assert result['complete'] and result['condition'] == 'reorder'
    record = dict(episode=result['episode'], seed=result['seed'], arm=frame['arm'],
                  placement_entered=5 in events, placement_step_passed=6 in events)
    if not record['placement_entered']:
        return record
    end = events.get(6, result['steps'])
    window = [point for point in saved['trace'] if events[5] < point['commands'] <= end]
    assert all(point['k'] == 6 for point in window)
    record.update(entry_action=events[5], end_action=end, first_open=None)
    for point in window:
        if not point['state'][frame['arm'] + '_open']:
            continue
        action = point['commands']
        positions = point['objects']
        gap = dist(positions['block2'][:2], positions['block3'][:2])
        call_start = max(call['command_index'] for call in result['calls']
                         if call['command_index'] < action)
        record['first_open'] = dict(action=action, actions_since_policy_call=action-call_start,
                                    xy_m=gap, outside_xy=gap >= XY_LIMIT_M)
        break
    return record


def summarize(records):
    observed = [r for r in records if r.get('first_open')]
    outside = [r for r in observed if r['first_open']['outside_xy']]
    inside = [r for r in observed if not r['first_open']['outside_xy']]
    return dict(completed=len(records), entered=sum(r['placement_entered'] for r in records),
                first_open=len(observed), outside_xy=len(outside), inside_xy=len(inside),
                outside_and_placement_passed=sum(r['placement_step_passed'] for r in outside),
                inside_and_placement_passed=sum(r['placement_step_passed'] for r in inside),
                outside_within_first_14_actions_of_call=sum(
                    r['first_open']['actions_since_policy_call'] < 15 for r in outside),
                median_xy_at_first_open_cm=100 * median(r['first_open']['xy_m'] for r in observed),
                median_actions_since_policy_call=median(
                    r['first_open']['actions_since_policy_call'] for r in observed))


def main():
    output = dict(source=str(RUNS), task=TASK, stage_index=6, xy_threshold_m=XY_LIMIT_M,
                  open_definition='First post-action state in the placement window with '
                  'the prescribed arm gripper target >0.8 (normalized command).',
                  xy_definition='Planar Euclidean distance between simulated block2 and '
                  'block3 center positions after that action, in metres.',
                  window='After the action passing step 5, through the action passing step 6 '
                  'or last episode action if unpassed. Time since policy call is one-indexed.',
                  models={})
    for model in ('expanded_bn', 'expanded_plain'):
        task_dir = RUNS / model / TASK / 'episodes' / TASK
        records = [read_episode(p) for p in sorted(task_dir.glob('episode*')) if p.is_dir()]
        assert len(records) == len({r['seed'] for r in records}) == 50
        output['models'][model] = dict(summary=summarize(records), episodes=records)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
