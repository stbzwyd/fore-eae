"""Frozen panels and paths shared by the semantic closed-loop jobs and reporter."""
from pathlib import Path
from rgb_order import DIRECTIONAL, RGB
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
OLD = E / 'validation/stepcmd_closedloop_20261117'
REORDER = E / 'validation/reorder_closedloop_20261117'
OUT = E / 'validation/semantic_step_gate_20261118'
LEGACY = E / 'eval/reorder_closedloop_20261117'
NATIVE = E.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
sys.path.append(str(LEGACY))
from reorder_common import atomic, now, read, sha

MODELS = ('B0', 'expanded_plain', 'expanded_bn')
BLOCKS = ('stack_blocks_three', 'blocks_ranking_rgb')
TASKS = (*BLOCKS, 'pick_diverse_bottles', 'pick_dual_bottles', 'click_bell')
CONDITIONS = ('reorder', 'goalstep', 'taskcmd')
VERSION = 'semantic_step_gate_20261118'
PANEL = read(OLD/'PANEL.json')
PLAN = read(REORDER/'PLAN.json')

def cells(condition):
    tasks, models = (BLOCKS, MODELS) if condition == 'reorder' else (TASKS, MODELS[1:])
    return [(condition, model, task) for task in tasks for model in models]

def mandatory_cells():
    comparison = MODELS[1:]
    stacking = [('reorder', model, 'stack_blocks_three') for model in comparison]
    sorting = [(DIRECTIONAL, model, RGB) for model in comparison]
    return cells('goalstep') + stacking + sorting

def directory(condition, model, task):
    return OUT/'runs'/condition/model/task

def legacy_directory(condition, model, task):
    if condition == 'reorder':
        return REORDER/'runs_contact_v2'/model/task/'stepcmd'
    return OLD/'runs'/model/task/'taskcmd'

def scenes(condition, task):
    normal = PANEL['scenes'][task]
    if condition == DIRECTIONAL and task != RGB:
        raise ValueError(f'{DIRECTIONAL} only applies to {RGB}')
    if condition not in ('reorder', DIRECTIONAL):
        return normal
    changed = PLAN['scenes'][task]
    assert [(s['episode'],s['seed']) for s in normal] == [(s['episode'],s['seed']) for s in changed]
    return changed

def completed(path, task):
    result = {}
    for p in (path/'episodes'/task).glob('episode*/result.json'):
        row = read(p)
        if row.get('complete'):
            result[int(row['episode'])] = row
    return result

def taskcmd_reference(model, task):
    rows = completed(legacy_directory('taskcmd',model,task),task)
    expected = {s['episode']: s for s in scenes('taskcmd',task)}
    for ep, row in rows.items():
        assert row['condition']=='taskcmd' and row['execute_steps']==50
        if 'execution_schedule' in row:
            assert row['execution_schedule']=='fixed50'
        calls = row['calls']
        assert [call['command_index'] for call in calls] == list(range(0, row['steps'], 50))
        assert all(call['instruction']==expected[ep]['language'] for call in calls)
        assert row['seed']==expected[ep]['seed'] and row['language']==expected[ep]['language']
        assert row['checkpoint']==PANEL['models'][model]['checkpoint'] and row['replicate']==0
    return rows
