"""Registration for the supplemental wrist-only clean 50 x 100 evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import whole

BATCH = 'wrist-full50-20261120-r0'
ARM = 'sup_s42'
HOSTS = tuple(f'deepx-a100-40g-{i}' for i in (1, 2, 3))
MANIFEST = HERE / 'REGISTRATION.json'
OUT = HERE / 'whole' / ARM
CHECKPOINT = Path(whole.load(HERE.parent/'runtime'/ARM/'PASSED.json')['evidence']['checkpoint'])


def register():
    old = whole.load(HERE.parent / 'EVAL_CONTRACT.json')
    cfg = old['whole_task']
    source = Path(cfg['source_contract'])
    if whole.sha(source) != cfg['source_contract_sha256']:
        raise ValueError('Original frozen source contract changed')
    contract = whole.load(source)
    if (contract['action_horizon'],contract['execute_steps'],contract['denoise_steps']) != (50,50,10):
        raise ValueError('Wrong historical action protocol')
    if not (CHECKPOINT/'params/_METADATA').is_file() or CHECKPOINT.name!='3000':
        raise ValueError('Missing final wrist checkpoint')
    panels = {}
    for task, panel in contract['panels'].items():
        rows = whole.load(panel['path'])['accepted']
        if (len(rows)!=100 or whole.sha(panel['path'])!=panel['sha256'] or
                [dict(episode=i, **r) for i,r in enumerate(rows)]!=panel['scenes']):
            raise ValueError(f'Incompatible panel for {task}')
        panels[task] = dict(panel_path=panel['path'], sha256=panel['sha256'])
    reused = sorted(old['gates']['G1']['tasks'])
    remaining = sorted(set(panels)-set(reused))
    if len(panels)!=50 or len(remaining)!=46:
        raise ValueError('Expected four reused tasks and forty-six new tasks')
    for task in reused:
        directory = HERE.parent/'evaluation/whole'/ARM/task
        descriptor = whole.load(directory/'REGISTRATION.json')
        if (descriptor['checkpoint']!=str(CHECKPOINT) or descriptor['noise_contract']!=whole.R0 or
                descriptor['replicate']!=0 or descriptor['episodes']!=list(range(100)) or
                descriptor['historical_contract_sha256']!=cfg['source_contract_sha256']):
            raise ValueError(f'Incompatible G1 descriptor for {task}')
        desc_sha = whole.sha(directory/'REGISTRATION.json')
        n_success=0
        for row in contract['panels'][task]['scenes']:
            path = directory/'episodes'/task/f"episode{row['episode']:03d}"/'result.json'
            done = whole.load(path)
            if not done['complete'] or done['registration_sha256']!=desc_sha or any(done[k]!=row[k] for k in ('episode','seed','language')):
                raise ValueError(f'Incomplete or mismatched G1 episode {path}')
            n_success+=int(done['success'])
        summary=whole.load(directory/'SUMMARY.json')
        if summary['episodes']!=100 or summary['successes']!=n_success or summary['status']!='COMPLETE':
            raise ValueError(f'G1 summary mismatch for {task}')
    data=dict(batch=BATCH,model=ARM,checkpoint=str(CHECKPOINT),hosts=HOSTS,
              source_contract=str(source),source_contract_sha256=cfg['source_contract_sha256'],
              train_seed=42,noise_contract=whole.R0,replicate=0,protocol='clean',action_horizon=50,
              execute_steps=50,denoise_steps=10,episodes=list(range(100)),panels=panels,
              reused_tasks=reused,remaining_tasks=remaining,reused_episodes=400,new_episodes=4600,
              total_episodes=5000,plan='Wrist checkpoint only. New full-benchmark request; original G1 remains stopped.')
    data['hosts']=list(HOSTS)
    if MANIFEST.exists():
        if whole.load(MANIFEST)!=data:
            raise ValueError('Existing registration differs')
    else:
        whole.eae_launch.atomic(MANIFEST,data)


def panel(config, arm, task):
    manifest=whole.load(MANIFEST)
    if arm!=ARM or task not in manifest['remaining_tasks'] or manifest['source_contract_sha256']!=config['source_contract_sha256']:
        raise ValueError(f'Unregistered wrist full50 task {arm}/{task}')
    return manifest['panels'][task]


if __name__=='__main__':
    if sys.argv[1] in ('serve','worker'):
        whole.child(sys.argv.pop(1),task_lookup=panel)
    elif sys.argv[1]=='register':
        register()
        print(MANIFEST)
    else:
        cli=argparse.ArgumentParser()
        cli.add_argument('task')
        cli.add_argument('gpu',type=int)
        args=cli.parse_args()
        args.arm=ARM
        args.checkpoint=CHECKPOINT
        args.out=OUT/args.task
        fds=tuple(int(i) for i in os.environ['FORE_WRIST_FULL50_FDS'].split(','))
        whole.evaluate(args,hosts=HOSTS,task_lookup=panel,entrypoint=__file__,port_base=57300,
                       comparison_scope=BATCH,lock_fds=fds)
