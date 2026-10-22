"""CPU-only audit of counterfactual prerequisites in cached E0 expert plans.

Flags describe semantic prerequisites inferred from expert captions, not IK/contact feasibility.
No simulator is instantiated, no original result is changed, and no GPU is used.
"""
import argparse
import collections
import json
from pathlib import Path
import pickle

from eae_launch import atomic
import eae_run
import step_captions
from step_eval import instructions

HERE = Path(__file__).resolve().parent
HELD_VERBS = {'lift', 'lower', 'place', 'move_onto', 'release', 'carry', 'pour', 'shake', 'rotate'}


def annotate(frames, instructed, held, positions):
    issues = []
    for true, inst in zip(frames, instructed):
        arm, obj = inst['arm'], inst.get('obj')
        if obj is not None and inst['verb'] in HELD_VERBS and held.get(arm) != obj:
            issues.append(dict(kind='held_object_prerequisite_unverified', arm=arm, requested_object=obj,
                               inferred_held=held.get(arm), verb=inst['verb']))
        if obj in positions and inst['verb'] in ('grasp', 'hover', 'reach'):
            x = float(positions[obj][0])
            if (arm == 'left' and x > .05) or (arm == 'right' and x < -.05):
                issues.append(dict(kind='opposite_side_target_reachability_unknown', arm=arm, object=obj, x=x))
    return issues


def audit(source, tasks, episodes):
    rows, missing = [], []
    for scene in eae_run.scenes(tasks, episodes):
        task, episode = scene['task'], scene['episode']
        cache = source/task/f'episode{episode:03d}'/'expert.pkl'
        if not cache.exists():
            missing.append(dict(task=task, episode=episode)); continue
        initial, log, *_ = pickle.loads(cache.read_bytes())
        steps = step_captions.Episode(task, dict(actors=initial, steps=log)).steps()
        held = {'left': None, 'right': None}
        for k, step in enumerate(steps):
            positions = {o: a['xyz'] for o, a in initial.items()} if k == 0 else log[k-1]['actors_after']
            for condition, (text, inst) in instructions(scene, steps, k, ['arm', 'object']).items():
                issues = annotate(step['frames'], inst, held, positions)
                rows.append(dict(task=task, episode=episode, step=k, condition=condition, instruction=text,
                    caption=step['caption'], frames=step['frames'], instruction_frames=inst,
                    inferred_held_before=dict(held), issues=issues, oracle_subset=episode < 10 and k < 3,
                    physical_feasibility='unknown', source='cached_e0_expert'))
            # This is semantic state inferred from the true expert frames. It does not certify
            # successful contact, accessibility of a swapped object, or the absence of collisions.
            for frame in step['frames']:
                arm, verb = frame['arm'], frame['verb']
                if verb == 'grasp': held[arm] = frame.get('obj')
                elif verb in ('place', 'release', 'open'): held[arm] = None
    return rows, missing


def summarize(rows):
    result = {}
    for condition in ('arm', 'object'):
        selected = [r for r in rows if r['condition'] == condition]
        counts = collections.Counter(i['kind'] for r in selected for i in {v['kind']: v for v in r['issues']}.values())
        verbs = collections.Counter('+'.join(f['verb'] for f in r['instruction_frames']) for r in selected)
        result[condition] = dict(conditions=len(selected), flags=dict(counts), verbs=dict(verbs),
            task_conditions=dict(collections.Counter(r['task'] for r in selected)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=HERE/'results/e0_b0_dev8')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((args.source/'spec.json').read_text())
    rows, missing = audit(args.source, spec['tasks'], spec['episodes'])
    value = dict(source=str(args.source), expected_scenes=len(spec['tasks'])*len(spec['episodes']),
        cached_scenes=len(spec['tasks'])*len(spec['episodes'])-len(missing), missing_expert=missing,
        all=summarize(rows), oracle_subset=summarize([r for r in rows if r['oracle_subset']]),
        interpretation='Prerequisite flags only; unknown feasibility remains unknown. No geometry or planning was run.')
    atomic(args.out, value)
    args.out.with_suffix('.rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({k:value[k] for k in ('cached_scenes','expected_scenes','all','oracle_subset')}, indent=2))


if __name__ == '__main__': main()
