"""CPU-only checks for the finite early H20 campaign; never queries real GPUs."""
import argparse
from contextlib import redirect_stdout
import fcntl
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import early_eval_queue as q
import generate_eval_scenes as scenes
import prepare_eval as prep


def main():
    checks = {}
    p = q.read(q.HERE/'EVAL_PLAN.json')
    selected = q.tasks()
    assert selected[:8] == p['cf_unseen_tasks8'] and len(selected) == 16
    checks['held8_first_newcf8_second_same_reserved_seeds'] = True
    with tempfile.TemporaryDirectory(prefix='early_cpu_', dir=q.HERE) as folder:
        temp = Path(folder); root = temp/'scenes'
        for task in selected:
            accepted = []
            for ep in range(20):
                cache = root/'expert'/task/f'episode{ep:03d}'/'expert.pkl'
                cache.parent.mkdir(parents=True, exist_ok=True); cache.write_bytes(b'CPU fixture, never simulator input')
                accepted.append(dict(task=task, episode=ep, seed=p['candidates'][task]['first_seed']+ep,
                    language='fixture', expert_cache=str(cache), expert_sha256=prep.sha(cache),
                    plan_sha256=prep.sha(q.HERE/'EVAL_PLAN.json'), coverage={}))
            q.atomic(root/'runtime'/task/'COMPLETE.json', dict(complete=True, accepted=accepted))
            prep.write(root/'panels'/(task+'.json'), dict(task=task, complete=True, accepted=[dict(seed=r['seed'], language=r['language']) for r in accepted]))
        with redirect_stdout(io.StringIO()):
            assert scenes.freeze(argparse.Namespace(root=root, tasks=','.join(selected))) == 0
        manifest=q.read(root/'MANIFEST.json')
        assert manifest['tasks']==selected and manifest['scenes']==320
        checks['subset_freeze320_keeps_original_plan_sha'] = manifest['plan_sha256']==prep.sha(q.HERE/'EVAL_PLAN.json')
        models=q.read(q.HERE/'MODEL_REGISTRY.json'); models.update(q.read(q.HERE/'MODEL_REGISTRY_CALIBRATION.json'))
        prep.write(temp/'models.json', models)
        for label, names, count in [('paired', ','.join(q.MODELS), 96), ('calibration', 'b0_calibration', 16)]:
            args=argparse.Namespace(scene_root=root, output=temp/label, models=temp/'models.json', select=names,
                label='early_h20_'+label, machine='h20-4', tasks=','.join(selected), e0_only=True)
            with redirect_stdout(io.StringIO()): prep.jobs(args)
            jobs=[q.read(j['job']) for j in q.read(temp/label/'JOBS.json')['jobs']]
            assert len(jobs)==count and all(j['kind']=='e0' and len(j['episodes'])==20 for j in jobs)
            assert {t for j in jobs for t in j['tasks']}==set(selected)
            if label=='paired': assert {j['replicate'] for j in jobs}=={0,1}
            else: assert all(j['conditions']==['step'] and j['variant']=='base' for j in jobs)
        checks['96_paired_e0_plus16_b0_no_e1'] = True
        with patch.object(q, 'E', temp/'logical'):
            def smi(argv, **kw):
                return '0, GPU-test, 256\n' if '--query-gpu=index,uuid,memory.used' in argv else ''
            with patch.object(q.subprocess, 'check_output', side_effect=smi):
                locks=q.acquire(0); assert len(locks)==2
                assert q.acquire(0) is None
                for h in locks:h.close()
            with patch.object(q.subprocess, 'check_output', side_effect=['0, GPU-test, 257\n','']): assert q.acquire(0) is None
            with patch.object(q.subprocess, 'check_output', side_effect=['0, GPU-test, 0\n','GPU-test, 123\n']): assert q.acquire(0) is None
        checks['both_locks_and_actual_memory_process_guard'] = True
        with patch.object(q, 'E', temp/'logical'), patch.object(q, 'SHARED', temp/'shared'):
            ev=q.E/'eval/craft_h20_20261101'
            assert q.priority_pending()[0]=='WAIT_S43_REGISTRATION'
            import s43_priority_20261104 as gate
            q.atomic(ev/'REGISTRY.json', {'jobs':[dict(name=n,batch_id=gate.BATCH) for n in gate.EXPECTED]})
            q.atomic(ev/'runtime/state.json', {'jobs':{n:{'status':'RUNNING'} for n in gate.EXPECTED}})
            assert q.priority_pending()[0]=='S43_E0'
            q.atomic(ev/'runtime/state.json', {'jobs':{n:{'status':'COMPLETE'} for n in gate.EXPECTED}})
            assert q.priority_pending()==[]
        checks['all9_s43_terminal_before_any_new_early_gpu_job'] = True
        with patch.object(q, 'SHARED', temp):
            c=q.Campaign(temp/'campaign',temp/'models.json',[0,1])
            d=temp/'attempt'; d.mkdir()
            c.command('prepare_eval.py','--help')
            with patch.dict(q.os.environ, {'CUDA_VISIBLE_DEVICES':'4'}, clear=False):
                env=c.environment(d,3,False,[])
                assert 'CUDA_VISIBLE_DEVICES' not in env
                assert env['OPENPI_DATA_HOME'].startswith(str(c.root))
                env=c.environment(d,3,True,[]);assert env['CUDA_VISIBLE_DEVICES']=='3'
            checks['physical_gpu_inheritance_and_shared_caches'] = True
    forbidden=('import queue_data','claim_drain(', 'data.drain(')
    assert all(x not in (q.HERE/'early_eval_queue.py').read_text() for x in forbidden)
    checks['no_a100_drain_import_or_mutation'] = True
    output=dict(status='PASS',checks=checks,gpu_launched=False,remote_calls=False)
    q.atomic(q.HERE/'EARLY_EVAL_CPU_CHECKS.json',output)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
