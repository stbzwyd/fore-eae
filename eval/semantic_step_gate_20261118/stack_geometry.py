"""CPU-only, action-boundary geometry of the first two placements in reverse stacking."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import median

from semantic_monitor import BLOCK_HEIGHT_M, STACK_XY_M, STACK_Z_TOL_M
from suite import MODELS, OUT, atomic, read

TASK = 'stack_blocks_three'


def xy_distance(a, b):
    return math.dist(a[:2], b[:2])


def analyze_episode(directory, row):
    saved = read(directory / 'step_state_trace.json')
    trace = {point['commands']: point for point in saved['trace']}
    if sorted(trace) != list(range(1, row['steps'] + 1)):
        raise ValueError(f'Incomplete action-boundary series: {directory}')
    events = {event['step']: event['commands'] for event in row['step_events']}
    first = row['semantic']['first_grasp']
    result = dict(episode=row['episode'], seed=row['seed'], finished_utc=row['finished_utc'],
                  gate_version=row['gate_version'], first_grasp=first,
                  native_success=row['native_success'], default_ever=row['semantic']['default_ever'],
                  completed_steps=row['max_k'], changed_success=row['semantic']['changed_sequence_success'],
                  advance_commands=events, source=str(directory / 'result.json'))
    initial = trace[1]['objects']
    if 2 in events:
        blue = trace[events[2]]['objects']['block3']
        expert_blue = saved['expert_log'][2]['actors_after']['block3']
        result['blue_table_place'] = dict(command=events[2],
            caption=saved['expert_steps'][2]['caption'],
            error_from_expert_xy_m=xy_distance(blue, expert_blue),
            moved_from_start_xy_m=xy_distance(blue, initial['block3']))
    if 3 in events:
        green = trace[events[3]]['objects']['block2']
        orig = initial['block2']
        planned = next(frame['arm'] for frame in saved['expert_steps'][4]['frames']
                       if frame['verb']=='grasp' and frame['obj']=='block2')
        result['green_grasp_entry'] = dict(command=events[3], original_xy_m=orig[:2], live_xy_m=green[:2],
            moved_from_start_xy_m=xy_distance(green, orig), planned_hand=planned,
            side_changed=green[0]*orig[0]<0, live_side=('left' if green[0]<0 else 'right'),
            grasp_advanced=(4 in events))
    if 5 in events:
        frame = saved['expert_steps'][6]['frames'][0]
        if (frame['verb'],frame['obj'],frame['target']) != ('place','block2','block3'):
            raise ValueError(f'Expected green-on-blue at step 6: {directory}')
        samples = []
        for point in trace.values():
            if point['k'] != 6:
                continue
            green, blue = (point['objects'][key] for key in ('block2','block3'))
            near = xy_distance(green, blue)
            height_ok = abs(green[2]-blue[2]-BLOCK_HEIGHT_M)<STACK_Z_TOL_M
            samples.append((near, height_ok, point['state'][frame['arm']+'_open']))
        if samples:
            result['green_on_blue'] = dict(observed_actions=len(samples),
                min_xy_m=min(s[0] for s in samples), xy_ever=any(d<STACK_XY_M for d,h,o in samples),
                height_ever=any(h for d,h,o in samples), open_ever=any(o for d,h,o in samples),
                geometry_simultaneous_ever=any(d<STACK_XY_M and h for d,h,o in samples),
                open_and_geometry_simultaneous_ever=any(d<STACK_XY_M and h and o for d,h,o in samples))
    return result


def summarize(rows):
    blue = [r['blue_table_place'] for r in rows if 'blue_table_place' in r]
    green = [r['green_grasp_entry'] for r in rows if 'green_grasp_entry' in r]
    placements = [r['green_on_blue'] for r in rows if 'green_on_blue' in r]
    def median_field(records, field):
        return median([r[field] for r in records]) if records else None
    return dict(episodes=len(rows), first_correct=sum(bool((r['first_grasp'] or {}).get('compliant')) for r in rows),
        completed_steps_hist=dict(sorted(Counter(r['completed_steps'] for r in rows).items())),
        blue_placed=len(blue), blue_expert_xy_error_median_m=median_field(blue,'error_from_expert_xy_m'),
        blue_expert_xy_error_gt_5cm=sum(r['error_from_expert_xy_m']>.05 for r in blue),
        at_green_grasp=len(green), green_displacement_median_m=median_field(green,'moved_from_start_xy_m'),
        green_displacement_gt_10cm=sum(r['moved_from_start_xy_m']>.10 for r in green),
        green_side_changed=sum(r['side_changed'] for r in green),
        green_side_different_from_planned_hand=sum(r['live_side']!=r['planned_hand'] for r in green),
        median_green_displacement_m_by_grasp_advanced={
            str(advanced):median_field([r for r in green if r['grasp_advanced']==advanced],'moved_from_start_xy_m')
            for advanced in (False,True)},
        green_on_blue_observed=len(placements), green_blue_min_xy_median_m=median_field(placements,'min_xy_m'),
        green_on_blue_counts={k:sum(p[k] for p in placements) for k in (
            'xy_ever','height_ever','open_ever','geometry_simultaneous_ever','open_and_geometry_simultaneous_ever')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,default=OUT/'runs')
    parser.add_argument('--output',type=Path,default=OUT/'STACK_GEOMETRY.json')
    parser.add_argument('--as-of', type=datetime.fromisoformat,
                        help='Reproduce a snapshot by its ISO timestamp including timezone.')
    args = parser.parse_args()
    snapshot = args.as_of or datetime.now(timezone.utc)
    if snapshot.utcoffset() is None:
        parser.error('--as-of requires a timezone')
    report = dict(snapshot_utc=snapshot.isoformat(), run_root=str(args.run_root), task=TASK, condition='reorder',
                  sampling='One measurement after each policy action. Start is the first recorded boundary. '
                           'Green grasp entry is the action advancing k=3 to 4. '
                           'Changing x side describes position, not whether the prescribed hand can reach.',
                  distance_units='metres; xy Euclidean; positive x is the robot right',
                  green_on_blue=dict(xy_less_than_m=STACK_XY_M, dz_target_m=BLOCK_HEIGHT_M,
                                     dz_tolerance_m=STACK_Z_TOL_M), models={})
    for model in MODELS:
        rows = []
        cell = args.run_root/'reorder'/model/TASK/'episodes'/TASK
        for file in sorted(cell.glob('episode*/result.json')):
            row = read(file)
            if not row.get('complete') or datetime.fromisoformat(row['finished_utc'])>snapshot:
                continue
            if (row['task'],row['model'],row['condition']) != (TASK,model,'reorder'):
                raise ValueError(f'Wrong episode identity: {file}')
            rows.append(analyze_episode(file.parent,row))
        report['models'][model] = dict(summary=summarize(rows),episodes=rows)
    atomic(args.output,report)


if __name__=='__main__':
    main()
