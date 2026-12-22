"""CPU-only, lossless freeze of existing evaluation expert caches; no simulator import."""
from pathlib import Path
import collections, datetime, hashlib, json, math, os, pickle, sys
import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / 'eval'))
import step_captions
OLD = E / 'eval/results/e0_b0_dev8'
FILL = E / 'eval/results/a100r2_20261030_e0_fm43_r0'
ORIGINAL = E / 'eval/scene_manifest_20261029_100pt/ORIGINAL20.json'

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(v): return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
def write_once(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_bytes() == b, 'Refuse overwrite: ' + str(p)
        return
    with p.open('xb') as f:
        f.write(b); f.flush(); os.fsync(f.fileno())
    p.chmod(0o444)
def num(v, shape=None):
    a=np.asarray(v,dtype=float)
    assert np.isfinite(a).all()
    if shape is not None: assert a.shape==shape, (a.shape,shape)
    return a

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only call required'
    contract=json.loads(ORIGINAL.read_text()); records=[]; totals=collections.Counter(); drifts=[]
    for task, scenes in contract['tasks'].items():
        assert len(scenes)==20
        for sc in scenes:
            ep=sc['episode'];rel=Path(task)/f'episode{ep:03d}'/'expert.pkl'
            src=OLD/rel if (OLD/rel).is_file() else FILL/rel
            source_kind='original_e0_b0_cache' if src==OLD/rel else 'fixed_fm43_r0_fill_missing_only'
            raw=src.read_bytes(); fmraw=(FILL/rel).read_bytes()
            assert sha(raw)==sha(fmraw), 'Frozen selection does not equal FM43 r0 expert: '+str(rel)
            pack=pickle.loads(raw);assert isinstance(pack,tuple) and len(pack)==4
            initial, log, paths, expert_s=pack
            assert isinstance(initial,dict) and initial and isinstance(log,list) and log
            assert set(paths)=={'left_joint_path','right_joint_path'}
            assert math.isfinite(expert_s) and expert_s>=0
            for name,actor in initial.items():
                assert isinstance(actor,dict) and 'model'in actor
                num(actor['xyz'],(3,))
            previous=0
            for i,step in enumerate(log):
                for key in ['start','end','arms','primitives','plan_success','actors_after','robot_after']: assert key in step
                assert step['start']==previous and step['end']>step['start']
                previous=step['end'];assert step['plan_success'] is True
                assert set(step['arms'])<={'left','right'}
                assert isinstance(step['primitives'],list)
                for xy in step['actors_after'].values():num(xy,(3,))
                for side in ('left','right'):
                    num(step['robot_after'][side+'_ee'],(3,))
                    assert isinstance(step['robot_after'][side+'_closed'],(bool,np.bool_))
            path_count=0;path_shapes=[]
            for side,lst in paths.items():
                assert isinstance(lst,list)
                for path in lst:
                    assert isinstance(path,dict) and path['status']=='Success'
                    a=num(path['position']);v=num(path['velocity'])
                    assert a.ndim==2 and a.shape[0]>0 and a.shape[1]==6 and v.shape==a.shape
                    path_count+=1;path_shapes.append({'side':side,'shape':list(a.shape),'dtype':str(np.asarray(path['position']).dtype)})
            assert path_count>0
            steps=step_captions.Episode(task,dict(actors=initial,steps=log)).steps()
            assert len(steps)==len(log)
            result_path=src.parent/'result.json';result=json.loads(result_path.read_text())
            fmresult_path=(FILL/rel).parent/'result.json';fr=json.loads(fmresult_path.read_text())
            for res in [result,fr]:
                assert res.get('complete') is True and not res.get('skipped')
                assert all(res[k]==v for k,v in dict(task=task,episode=ep,seed=sc['seed'],language=sc['language']).items())
                assert res['steps']==steps
                assert res['expert']==[{k:l[k] for k in ('robot_after','actors_after')} for l in log]
            assert set(r['step'] for r in fr['rollouts'])==set(range(len(log)))
            rollout_drift=[]
            for r in fr['rollouts']:
                assert isinstance(r['start'],dict) and isinstance(r['instruction'],str)
                num(r['start']['left_ee'],(3,));num(r['start']['right_ee'],(3,))
                v=float(r['replay_drift']);assert math.isfinite(v) and v>=0
                rollout_drift.append(v);drifts.append(v)
            target=HERE/rel;write_once(target,raw)
            assert target.read_bytes()==raw
            row={'task':task,'episode':ep,'seed':sc['seed'],'language':sc['language'],'split':'evaluation_only_original160',
                 'source_kind':source_kind,'source_path':str(src),'source_sha256':sha(raw),'bytes':len(raw),
                 'target_path':str(target),'target_relative_path':str(rel),'target_sha256':sha(target.read_bytes()),
                 'fm43_r0_identical_sha256':sha(fmraw),'source_result_path':str(result_path),'source_result_sha256':sha(result_path.read_bytes()),
                 'fm43_result_path':str(fmresult_path),'fm43_result_sha256':sha(fmresult_path.read_bytes()),
                 'steps':len(log),'steps_sha256':sha(canonical(steps)),'initial_actor_keys':sorted(initial),
                 'path_count':path_count,'path_shapes':path_shapes,'expert_seconds_historical':expert_s,
                 'fm43_rollout_rows':len(fr['rollouts']),'historical_replay_drift_max':max(rollout_drift)}
            records.append(row);totals[source_kind]+=1;totals['bytes']+=len(raw);totals['steps']+=len(log);totals['paths']+=path_count
    assert len(records)==160 and totals['original_e0_b0_cache']==129 and totals['fixed_fm43_r0_fill_missing_only']==31
    assert len({(r['task'],r['episode'])for r in records})==160
    manifest={'schema_version':1,'name':HERE.name,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'status':'CPU_FROZEN_COMPLETE_GPU_REPLAY_NOT_PERFORMED','selection_rule':'For every original task/episode use existing e0_b0_dev8 expert.pkl if present; otherwise fill from first completed FM43 r0. No model-success-based choice; no replanning; copied bytes unchanged.',
              'split':'evaluation_only','not_training_data':True,'training_seed_rule':'This is an existing evaluation scene panel (original seeds around100000), not generated training demonstrations. Do not feed it into training; all newly generated training scenes still require seed>=200000.',
              'original_scene_contract':str(ORIGINAL),'original_scene_contract_sha256':sha(ORIGINAL.read_bytes()),
              'source_roots':{'original':str(OLD),'fill':str(FILL)},'totals':dict(totals),
              'compatibility':'All160 selected pickle bytes exactly match a100r2_20261030_e0_fm43_r0. Other old runs require per-scene expert SHA verification; same caption/key is insufficient.',
              'differences_from_old_h20_panel':['Old H20 reports skipped hammer episodes5,15,18 and ranking episode12; this full160 panel includes them.','Old source physically contains only129 caches; prior launchers silently planned31 missing scenes separately. This panel freezes all160 before evaluation.','Metric eligibility/trivial filtering must follow the frozen scorer on actual shared-start records; do not force old102/90/174/116/638 denominators.'],
              'limitations':['CPU structure/provenance validation only; no fresh simulator or GPU replay in this preparation.','Pickle stores initial actor positions, primitive log and joint paths, not a full serialized simulator state or RGB observation. Replay still builds scene from frozen task/seed; live validation must compare replay start states across models.','Canonical fill was chosen after prior unpaired evaluations existed, so mark as corrected evaluation protocol, preserve all earlier results.'],
              'script_sha256':sha(Path(__file__).read_bytes()),'caption_code_sha256':sha(Path(step_captions.__file__).read_bytes()),'entries':records}
    write_once(HERE/'MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2).encode()+b'\n')
    acceptance={'status':'PASS_CPU_ONLY','cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'scene_count':160,'old_caches':129,'fill_caches':31,'source_equals_target':160,'target_equals_fm43_r0':160,'tuple_structure_valid':160,'metadata_and_step_caption_match':160,'successful_finite_joint_paths':totals['paths'],'steps':totals['steps'],'missing':[],'errors':[],
                'historical_fm43_rollout_rows':len(drifts),'historical_fm43_replay_drift_max':max(drifts),'historical_fm43_replay_drift_p95':float(np.quantile(drifts,.95)),
                'gpu_validation_performed':False,'training_started':False,'evaluation_started':False,'manifest_sha256':sha((HERE/'MANIFEST.json').read_bytes()),'source_root_for_future_expert_source':str(HERE)}
    write_once(HERE/'CPU_VALIDATION.json',json.dumps(acceptance,ensure_ascii=False,indent=2).encode()+b'\n')
    print(json.dumps(acceptance,ensure_ascii=False))

if __name__=='__main__':main()
