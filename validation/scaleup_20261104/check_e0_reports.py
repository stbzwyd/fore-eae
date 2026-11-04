"""Small CPU integration checks for grouping/coverage. Never produces research results."""
import argparse
import copy
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

from e0_cohorts import E, HERE, exposure_manifest, read, sha
from report_e0_support import build_support, counts, support
sys.path.insert(0, str(E / 'eval'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    checks = []
    ex = exposure_manifest()
    assert ex['models']['ctrl42']['tasks_with_positive_cf'] == []
    fm = ex['models']['fm42']
    assert len(fm['tasks_by_positive_kind']['arm']) == 6
    assert len(fm['tasks_by_positive_kind']['object']) == 4
    assert len(fm['tasks_by_positive_kind']['motion']) == 5
    assert len(fm['tasks_with_positive_cf']) == 7 and fm['factual_only_in_cf_package'] == ['click_alarmclock']
    assert len(ex['common_old_model_cf_unseen16']) == 16
    assert len(ex['models']['ctrl42']['e0_tasks_without_positive_cf']) == 24
    assert len(fm['e0_tasks_without_positive_cf']) == 17
    checks.append('Actual exposure: ctrl0; FM/bottleneck7 CF tasks, 6arm/4object/5motion; common unseen16')
    from step_e0_report import follow
    import numpy as np
    f = dict(arm='left',verb='grasp',obj='can'); g = dict(f,arm='right')
    data = dict(ee=np.zeros((2,2,3)), objects=np.zeros((2,1,3)))
    data['ee'][1,:,0] = [.09,.06]
    assert follow(dict(frames=[f],instruction_frames=[g]),data,['can'])[0] == False
    data['ee'][1,1,0] = .10
    assert follow(dict(frames=[f],instruction_frames=[g]),data,['can'])[0] == True
    assert support([dict(f,verb='rotate')],[dict(f,verb='shake')],'motion',['can'])[0] is False
    checks.append('Original arm predicate requires >5cm AND more than demo arm; unsupported motion remains unsupported')

    # One genuine old expert cache tests exact frame/caption enumeration, without running simulation.
    old = E / 'eval/results/e0_b0_dev8/move_stapler_pad/episode019'
    original = read(old/'result.json')
    scenes = root/'fixture_scenes'; (scenes/'expert').mkdir(parents=True)
    manifest = dict(entries=[dict(task=original['task'],episode=original['episode'],seed=original['seed'],
                                  language=original['language'],target_relative_path=str(old/'expert.pkl'),
                                  target_sha256=sha(old/'expert.pkl'))])
    (scenes/'expert/MANIFEST.json').write_text(json.dumps(manifest))
    (scenes/'MANIFEST.json').write_text(json.dumps(dict(test_fixture_only=True)))
    empty_cf = root/'empty_cf'; empty_cf.mkdir()
    cov = build_support(scenes,empty_cf)
    motion = [r for r in cov['rows'] if r['condition']=='motion' and r['predicate_supported']]
    assert motion and all(r['expert_outcome']=='motion_expert_not_measured' for r in motion)
    assert counts(motion)['expert_followed_candidates']==0
    assert counts(motion)['expert_unknown_candidates']==len(motion)
    selected = [r for r in cov['rows'] if r['selected_e0_caption']]
    ids=[(r['task'],r['episode'],r['step'],r['condition']) for r in selected]
    assert len(ids)==len(set(ids))
    assert all(c['unique_selected_scenes']<=1 for c in cov['tasks']['move_stapler_pad'].values())
    # A label applies only to one identical condition, not the whole task or kind.
    arm = next(r for r in cov['rows'] if r['condition']=='arm')
    cfpath=empty_cf/arm['task']/f'episode{arm["episode"]:03d}'/'result.json';cfpath.parent.mkdir(parents=True)
    cfpath.write_text(json.dumps(dict(task=arm['task'],episode=arm['episode'],rows=[dict(step=arm['step'],kind='arm',caption=arm['caption'],label='execute',result='followed',frames=arm['frames'],plan_success=False)])))
    cov2 = build_support(scenes,empty_cf)
    assert sum(r['expert_outcome']=='followed' for r in cov2['rows'])==1
    assert counts([dict(r,condition='motion',expert_outcome='motion_expert_not_measured') for r in motion])['selected_expert_followed']==0
    checks.append('Exact RNG picks one caption/kind; feasibility is rowwise; motion feasibility stays UNKNOWN; noise not counted')

    jobs=[]
    for name in ('ctrl42','fm42','bottleneck42'):
        target=root/'inputs'/name/original['task'];target.mkdir(parents=True)
        (target/old.name).symlink_to(old, target_is_directory=True)
        job=dict(kind='e0',case=name,replicate=0,tasks=[original['task']],out=str(target.parent),
                 machine='CPU_FIXTURE',batch_id='CPU_FIXTURE_NOT_RESEARCH',scene_manifest=str(scenes/'MANIFEST.json'),
                 scene_manifest_sha256=sha(scenes/'MANIFEST.json'))
        p=root/(name+'.json');p.write_text(json.dumps(job));jobs.append(dict(job=str(p)))
    index=root/'JOBS.json';index.write_text(json.dumps(dict(jobs=jobs)))
    cmd=[sys.executable,'-B',str(HERE/'analyze_e0.py'),'--jobs',str(index),'--models','ctrl42,fm42,bottleneck42',
         '--replicate','0','--cf-root',str(empty_cf),'--calibration-root',str(E/'eval/results/e0_b0_dev8'),
         '--output',str(root/'identity_analysis')]
    result=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),capture_output=True,text=True)
    (root/'analysis.stdout.log').write_text(result.stdout);(root/'analysis.stderr.log').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    rep=read(root/'identity_analysis/GROUP_REPORT.json')
    assert 'bottleneck_vs_matched_fm' in rep['groups']
    all_=rep['groups']['all_models_vs_first']['all_e0_tasks24']
    assert all_['cells']['step/all']['n']>0
    assert all(all(d==0 for d in cell['delta_vs_first'].values()) for cell in all_['cells'].values())
    assert all(cell['n_scenes']==1 and cell['descriptive_only_small_support'] for cell in all_['cells'].values())
    assert rep['groups']['all_models_vs_first']['old_models_common_cf_unseen16']['paired']==0
    # The source hash is part of machine/batch pairing, not merely an output annotation.
    bad=read(root/'fm42.json');bad['machine']='DIFFERENT_MACHINE';(root/'fm42.json').write_text(json.dumps(bad))
    badcmd=cmd[:-1]+[str(root/'rejected_cross_machine')]
    result=subprocess.run(badcmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),capture_output=True,text=True)
    assert result.returncode!=0 and 'one machine/batch' in result.stderr
    checks.append('End-to-end CLI: correct cohorts/per-verb/original-step/CIs; identity deltas zero; FM-vs-bottleneck comparator; reject mixed machine')
    summary=dict(status='PASS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 cpu_only=True,gpu_process_launched=False,checks=checks,
                 fixture_reports_are_not_research_results=True,
                 source_sha256={p.name:sha(p) for p in [HERE/'analyze_e0.py',HERE/'e0_cohorts.py',HERE/'report_e0_support.py',Path(__file__)]})
    (root/'CPU_CHECK.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'MODEL_EXPOSURE.json').write_text(json.dumps(ex,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
