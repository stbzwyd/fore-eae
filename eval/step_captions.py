"""Step instructions and counterfactual instructions from step_annotate.py's primitive log (no simulation).

Each step (one task-level move) gets a caption built from its primitives, arms and scene objects, e.g.
  grasp_actor(hammer, left)                 -> "grasp the hammer with the left arm"
  move_by_displacement(left, z=+0.07)       -> "lift the hammer with the left arm"      (left arm holds the hammer)
  place_actor(hammer, target near block)    -> "move the hammer onto the block"         (is_open=False)
  place_actor(block2, target 7 cm from block3) -> "place the medium block next to the small block"
  grasp_actor(laptop, left, pre_grasp_dis=0, grasp_dis=0) while holding it -> "open the laptop lid with the left arm"
  two arms doing the same thing to one object -> "lift the pot with both arms"
and counterfactuals of three kinds, each a caption the demo step does *not* satisfy:
  arm    : same step with the other arm
  object : same step with another scene object (manipulated object or target)
  motion : another motion on the same object(s) (grasp<->push, lift<->lower, place onto<->pick up from, ...)
plus 'other_step': the true captions of the episode's other steps (temporal counterfactual).
Nouns: task slots (block colours/sizes), then NOUNS, then the object's model (057_toycar -> toy car); identical
objects are told apart by their left-to-right order ("left bottle"). Objects the task keeps in a list have no
attribute name: they get a pseudo-key '#bread' (UNNAMED). Training captions (--out) drop moves that did not run and
merge consecutive moves with one caption (pulling a door open in ten moves is one step); step_eval.py keeps one step
per move.

  python step_captions.py --steps step_annotations/clean50 [--out <steps>/captions.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCENERY = {'wall', 'table'}
# task attribute -> noun; defaults to the object's model noun, else the attribute name (digits/underscores dropped)
NOUNS = {'alarm': 'alarm clock', 'pillbottle': 'pill bottle', 'box': 'block', 'target_box': 'target pad', 'pot': 'pot',
         'can': 'can', 'pad': 'pad', 'block': 'block', 'laptop': 'laptop lid', 'microwave': 'microwave door',
         'cabinet': 'cabinet drawer'}
# model name (number dropped) -> noun; defaults to the model name with '-' as space
MODEL_NOUNS = {'toycar': 'toy car', 'playingcards': 'playing cards', 'rubikscube': "Rubik's cube", 'kitchenpot': 'pot',
               'electronicscale': 'scale', 'displaystand': 'display stand', 'phonestand': 'phone stand',
               'paymentsign': 'QR code sign', 'tabletrashbin': 'trash bin', 'hamburg': 'hamburger', 'plasticbox': 'plastic box',
               'breadbasket': 'bread basket', 'woodenblock': 'wooden block', 'remotecontrol': 'remote control',
               'pillbottle': 'pill bottle', 'box': 'pad'}
# objects the scene can only tell apart by the task's own instruction slots
RGB = {'block1': 'red block', 'block2': 'green block', 'block3': 'blue block'}
TASK_NOUNS = {'blocks_ranking_size': {'block1': 'large block', 'block2': 'medium block', 'block3': 'small block'},
              'blocks_ranking_rgb': RGB, 'stack_blocks_two': RGB, 'stack_blocks_three': RGB}
UNNAMED = {'place_bread_basket': 'bread', 'put_bottles_dustbin': 'bottle'}  # noun of list-held objects (no attribute)
# objects things are put on / in: a target within RECEPTACLE[relation] m of one is on / in it (functional points are off-center)
RECEPTACLES = {'skillet': 'on', 'tray': 'on', 'plate': 'on', 'coaster': 'on', 'scale': 'on', 'stand': 'on',
               'displaystand': 'on', 'rack': 'on', 'plasticbox': 'in', 'shoe_box': 'in', 'basket': 'in',
               'breadbasket': 'in', 'dustbin': 'in', 'cabinet': 'in'}
RECEPTACLE = {'on': 0.15, 'in': 0.3}
POUR = {'deskbin'}  # held containers whose free moves empty them (dump_bin_bigbin)
OTHER = {'left': 'right', 'right': 'left'}
SIDES = {2: ('left', 'right'), 3: ('left', 'middle', 'right')}
DIRECTIONS = {'left': 'to the left', 'right': 'to the right', 'back': 'toward the robot', 'forward': 'away from the robot'}
FLIP = {'left': 'right', 'right': 'left', 'back': 'forward', 'forward': 'back'}
ON, NEAR = 0.03, 0.2  # target xy distance (m) to an object's center: on it / next to it (pot: 0.18)


def noun(name, model, task_nouns):
    if name in task_nouns: return task_nouns[name]
    if name in NOUNS: return NOUNS[name]
    if model:
        m = model.split('_', 1)[1] if model[:3].isdigit() else model
        return MODEL_NOUNS.get(m, m.replace('-', ' '))
    return ''.join(c for c in name if not c.isdigit()).replace('_', ' ').strip()


def place_name(xyz):
    x = xyz[0]
    return 'the middle of the table' if abs(x) < 0.1 else f'the {"left" if x < 0 else "right"} side of the table'


def place_phrase(where, verb):
    """'the middle of the table' -> 'in the middle of the table' (place) / 'to the middle of the table' (move)."""
    if verb == 'move_onto': return f'to {where}'
    return f'in {where}' if 'middle' in where else f'on {where}'


class Episode:
    """Walks the steps of one demo, tracking which object each arm holds, and phrases each step."""

    def __init__(self, task, episode):
        self.e, self.task = episode, task
        actors = episode['actors']
        self.objects = [k for k in actors if k not in SCENERY]
        self.nouns = {k: noun(k, actors[k].get('model'), TASK_NOUNS.get(task, {})) for k in self.objects}
        for name in set(self.nouns.values()):  # identical objects (two bottles, three bowls): by left-to-right order
            same = sorted((k for k in self.objects if self.nouns[k] == name), key=lambda k: actors[k]['xyz'][0])
            for k, side in zip(same, SIDES.get(len(same), ())): self.nouns[k] = f'{side} {name}'
        self.held = {'left': None, 'right': None}
        self.last = {'left': None, 'right': None}  # last object each arm acted on
        self.closed = {'left': False, 'right': False}  # gripper fully closed on nothing (a grasp then pushes)
        self.step, self.after = [], None  # primitives and end robot state of the step being phrased

    def target(self, xyz, exclude, positions):
        """(nearest object, 'on' | 'in' | 'next_to') of a target position, or (None, None) if no object is near.
        An object an arm holds is only a target when the target is on it (scanner onto the held tea box), or a
        receptacle (a drawer held open)."""
        if xyz is None: return None, None
        held = set(self.held.values())
        dist = lambda k: np.linalg.norm(np.asarray(positions[k][:2]) - xyz[:2])
        best = min((k for k in self.objects if k != exclude and (k not in held or k in RECEPTACLES or dist(k) < ON)),
                   default=None, key=dist)
        if best is None: return None, None
        d = dist(best)
        if best in RECEPTACLES and d < RECEPTACLE[RECEPTACLES[best]]: return best, RECEPTACLES[best]
        return (best, 'on') if d < ON else (best, 'next_to') if d < NEAR else (None, None)

    def unnamed(self, arm):
        """Pseudo-key of a grasped object without attribute name: '#bread', '#left bread' when both arms grasp one."""
        name = UNNAMED.get(self.task, 'object')
        if sum(q['primitive'] == 'grasp_actor' and 'actor' not in q for q in self.step) > 1: name = f'{arm} {name}'
        self.nouns['#'+name] = name
        return '#'+name

    def carry(self, arm, positions):
        """A free move (move_to_pose / raw Action) of an arm holding an object: where its gripper ends up."""
        obj, ee = self.held[arm], np.asarray(self.after[f'{arm}_ee'])
        to, relation = self.target(ee, obj, positions)
        return dict(arm=arm, obj=obj, verb='pour' if obj in POUR and to else 'carry', target=to, relation=relation,
                    where=None if to else place_name(ee))

    def phrase(self, p, positions, next_prims, prev_prims=()):
        """(semantic frame, caption) of one primitive. The frame is what counterfactuals rewrite."""
        arm, kind = p['arm'], p['primitive']
        actor = p.get('actor') or (self.unnamed(arm) if kind == 'grasp_actor' else None)
        frame = dict(arm=arm, obj=actor or self.held[arm] or self.last[arm])
        if kind == 'grasp_actor':
            if self.closed[arm]:  # closed gripper pushes the grasp point (press_stapler, turn_switch)
                frame['verb'] = 'press'
            elif self.held[arm] == actor and p.get('pre_grasp_dis', 0.1) == 0 and p.get('grasp_dis', 0) == 0:
                frame['verb'] = 'open_part'  # regrasp in place drags an articulated part (open_laptop, open_microwave)
            else:
                hover = p.get('grasp_dis', 0) >= 0.05 or any(n['primitive'] == 'move_by_displacement' and n.get('z', 0) < 0 for n in next_prims)
                frame['verb'] = 'hover' if hover else 'grasp'
                if not hover: self.held[arm] = actor
            self.last[arm] = actor
        elif kind == 'move_by_displacement':
            x, y, z = (p.get(a, 0) for a in 'xyz')
            near = [q.get('z') for q in (*prev_prims, *next_prims) if q['primitive'] == 'move_by_displacement' and q['arm'] == arm]
            if self.held[arm] and 'z' in p and any(o is not None and z*o <= 0 and (z or o) for o in near):
                frame['verb'] = 'shake'  # up/down alternation with a neighbouring move (shake_bottle*)
            elif z:
                frame['verb'] = ('lift' if self.held[arm] else 'raise') if z > 0 else ('lower' if self.held[arm] else 'press')
            elif x or y:
                way = ('left' if x < 0 else 'right') if abs(x) > abs(y) else ('back' if y < 0 else 'forward')
                if not self.held[arm]: frame.update(verb='shift', obj=None, dir=way)
                elif way in ('back', 'forward'): frame['verb'] = 'pull' if way == 'back' else 'push'
                else: frame.update(verb='slide', dir=way)
            else:  # orientation only
                frame['verb'] = 'rotate'
        elif kind == 'place_actor':
            to, relation = self.target(np.asarray(p['target_xyz']), frame['obj'], positions)
            frame.update(verb='place' if p.get('is_open', True) else 'move_onto',
                         target=to, relation=relation, where=None if to else place_name(p['target_xyz']))
            if p.get('is_open', True): self.held[arm] = None
            self.last[arm] = frame['obj']
        elif kind == 'open_gripper':
            frame['verb'] = 'release' if self.held[arm] else 'open'; self.held[arm] = None; self.closed[arm] = False
        elif kind == 'close_gripper':
            frame['verb'] = 'close' if p.get('pos', 0) == 0 else 'preshape'  # pos > 0: half closed before a grasp
            self.closed[arm] = p.get('pos', 0) == 0 and not self.held[arm]
        elif kind == 'back_to_origin':
            frame.update(verb='retract', obj=None)
        elif kind == 'move_to_pose':
            if self.held[arm]: return self.carry(arm, positions)
            frame['verb'] = 'reach'
        else:
            raise ValueError(kind)
        return frame

    def caption(self, f):
        arm, o = f['arm'], self.nouns.get(f.get('obj'), 'object')
        t = self.nouns.get(f.get('target')) if f.get('target') else None
        near, inside = f.get('relation') == 'next_to', f.get('relation') == 'in'
        if f['verb'] in ('place', 'move_onto'):
            dest = (f'next to the {t}' if near else (('in' if f['verb'] == 'place' else 'into') if inside else
                                                     ('on' if f['verb'] == 'place' else 'onto')) + f' the {t}') if t \
                else place_phrase(f['where'], f['verb'])
        elif f['verb'] == 'carry':
            dest = (f'next to the {t}' if near else f'over the {t}') if t else f'to {f["where"]}'
        else:
            dest = f'beside the {t}' if near else f'the {t}'
        return {
            'grasp': f'grasp the {o} with the {arm} arm',
            'hover': f'move the {arm} gripper above the {o}',
            'push': f'push the {o} with the {arm} arm',
            'lift': f'lift the {o} with the {arm} arm',
            'lower': f'put the {o} down with the {arm} arm',
            'raise': f'raise the {arm} arm',
            'press': f'press the {o} with the {arm} arm',
            'place': f'place the {o} {dest} with the {arm} arm',
            'move_onto': f'move the {o} {dest} with the {arm} arm',
            'pick_from': f'take the {o} out of the {t} with the {arm} arm' if inside else f'pick the {o} up from {dest} with the {arm} arm',
            'release': f'release the {o} from the {arm} gripper',
            'open': f'open the {arm} gripper',
            'close': f'close the {arm} gripper',
            'preshape': f'partly close the {arm} gripper',
            'retract': f'move the {arm} arm back',
            'reach': f'move the {arm} arm toward the {o}',
            'carry': f'move the {o} {dest} with the {arm} arm',
            'pour': f'empty the {o} into the {t} with the {arm} arm',
            'shake': f'shake the {o} with the {arm} arm',
            'rotate': f'rotate the {o} with the {arm} arm',
            'pull': f'pull the {o} with the {arm} arm',
            'slide': f'move the {o} {DIRECTIONS.get(f.get("dir"))} with the {arm} arm',
            'shift': f'move the {arm} arm {DIRECTIONS.get(f.get("dir"))}',
            'open_part': f'open the {o} with the {arm} arm',
            'close_part': f'close the {o} with the {arm} arm',
        }[f['verb']]

    def text(self, frames):
        """Caption of a step; one motion of both arms on one object reads 'with both arms'."""
        if len(frames) == 2 and frames[0]['arm'] != frames[1]['arm'] and \
                {k: v for k, v in frames[0].items() if k != 'arm'} == {k: v for k, v in frames[1].items() if k != 'arm'}:
            a = frames[0]['arm']
            return self.caption(frames[0]).replace(f'the {a} arm', 'both arms').replace(f'the {a} gripper', 'both grippers')
        return ' and '.join(self.caption(f) for f in frames)

    def counterfactuals(self, frames):
        """Rewrites of a step's frames; a two-arm step is rewritten one primitive at a time."""
        motion = {'grasp': 'push', 'hover': 'grasp', 'lift': 'lower', 'lower': 'lift', 'raise': 'press', 'press': 'raise',
                  'place': 'pick_from', 'move_onto': 'pick_from', 'release': 'close', 'open': 'close', 'close': 'open',
                  'preshape': 'open', 'shake': 'lower', 'rotate': 'lower', 'carry': 'lower', 'pour': 'lower', 'pull': 'push',
                  'open_part': 'close_part'}
        out = []
        for i, f in enumerate(frames):
            def variant(kind, **change):
                new = [dict(g) for g in frames]; new[i].update(change)
                out.append(dict(kind=kind, frames=new))
            if len(frames) == 1: variant('arm', arm=OTHER[f['arm']])
            if f.get('obj') is not None:
                for other in self.objects:
                    if other not in (f['obj'], f.get('target')) and self.nouns[other] != self.nouns[f['obj']]:
                        variant('object', obj=other)
            if f.get('target') is not None:
                for other in self.objects:
                    if other not in (f['obj'], f['target']) and self.nouns[other] != self.nouns[f['target']]:
                        relation = RECEPTACLES.get(other, 'on') if f['relation'] in ('on', 'in') else f['relation']
                        variant('object', target=other, relation=relation)
            if f['verb'] in ('slide', 'shift'):
                variant('motion', dir=FLIP[f['dir']])
            elif f['verb'] in motion and (f.get('obj') is not None or f['verb'] in ('raise', 'open', 'close', 'preshape')):
                if not (motion[f['verb']] == 'pick_from' and f.get('target') is None):
                    variant('motion', verb=motion[f['verb']])
        return out

    def steps(self, merge=False):
        """One step per move; merge=True (training captions): moves that did not run (failed plans) are dropped and
        consecutive moves with one caption become one step."""
        steps, prims = [], [list(s['primitives']) for s in self.e['steps']]
        for k in range(len(prims)-1):  # an arm's primitive built before the move that runs it (place_dual_shoes)
            nxt = self.e['steps'][k+1]
            for arm in ('left', 'right'):
                mine = [p for p in prims[k] if p['arm'] == arm]
                if len(mine) > 1 and arm in nxt['arms'] and not any(p['arm'] == arm for p in prims[k+1]):
                    for p in mine[:-1]: prims[k].remove(p); prims[k+1].append(p)
        for k, s in enumerate(self.e['steps']):
            # object positions when the step starts
            positions = {n: a['xyz'] for n, a in self.e['actors'].items()} if k == 0 else self.e['steps'][k-1]['actors_after']
            self.step, self.after = prims[k], s.get('robot_after')
            if prims[k]:
                frames = [self.phrase(p, positions, prims[k+1] if k+1 < len(prims) else [], prims[k-1] if k else [])
                          for p in prims[k]]
                # an arm moved by a raw Action next to the primitives (put_bottles_dustbin) while holding an object
                frames += [self.carry(a, positions) for a in s['arms'] if self.held[a] and all(p['arm'] != a for p in prims[k])]
            elif self.held[s['arms'][0]]:  # raw Action list moving a held object (dump_bin_bigbin)
                frames = [self.carry(s['arms'][0], positions)]
            else:  # raw Action list (e.g. click_alarmclock: move + close): a reach toward the object handled next
                arm = s['arms'][0]
                nxt = next((p.get('actor') for later in prims[k+1:] for p in later if p.get('actor')), None)
                obj = nxt or (self.objects[0] if len(self.objects) == 1 else None)
                frames = [dict(arm=arm, obj=obj, verb='hover' if 'close' in s['raw'][0] else 'reach')]
                self.last[arm] = obj
            steps.append(dict(start=s['start'], end=s['end'], frames=frames, caption=self.text(frames)))
        if merge:
            kept = []
            for step in steps:
                if step['end'] == step['start']: continue
                if kept and kept[-1]['caption'] == step['caption']: kept[-1]['end'] = step['end']
                else: kept.append(step)
            steps = kept
        for step in steps:
            seen = {step['caption']}
            cfs = []
            for cf in self.counterfactuals(step['frames']):
                text = self.text(cf['frames'])
                if text not in seen:
                    seen.add(text); cfs.append(dict(kind=cf['kind'], caption=text, frames=cf['frames']))
            cfs += [dict(kind='other_step', caption=o['caption'], frames=o['frames']) for o in steps
                    if o['caption'] not in seen and not seen.add(o['caption'])]
            step['counterfactuals'] = cfs
        return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='default <steps>/captions.json')
    args = parser.parse_args()
    out = {}
    for path in sorted(args.steps.glob('*.json')):
        if path.name in ('index.json', 'captions.json') or path.name.startswith('captions'): continue
        data = json.loads(path.read_text()); task = data['task']
        for e in data['episodes']:
            out[f'{task}/{e["episode"]}'] = Episode(task, e).steps(merge=True)
        first = out[f'{task}/{data["episodes"][0]["episode"]}']
        print(task, [s['caption'] for s in first])
        print('   cf:', [c['caption'] for c in first[0]['counterfactuals']])
    (args.out or args.steps/'captions.json').write_text(json.dumps(out, indent=1)+'\n')


if __name__ == '__main__':
    main()
