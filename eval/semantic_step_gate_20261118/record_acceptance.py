"""Publish the final expert gate once in the append-only experiment records."""
import fcntl
import sys
from suite import OUT, E, read, now

def record():
    p = OUT/'EXPERT_ACCEPTANCE.json'
    report = read(p)
    if report.get('status') not in ('FAIL','PASS'):
        return
    sys.path.insert(0,str(E/'eval'))
    import results_ledger_20261030 as ledger
    verdict = report['status']
    counts = '，'.join(f"{task} {n['passed']}/{n['attempted']} 场（要求 {n['required']}）"
                      for task,n in report['counts'].items())
    failure = report.get('first_failure') or {}
    step = failure.get('blocked_step') or {}
    reason = ''
    if failure:
        task = failure.get('task','')
        ep = failure.get('episode','')
        reason = f"；{task} episode{ep}，索引 {step.get('index','—')}，{step.get('caption','')}"
        if failure.get('technical_error'):
            reason += '，'+failure['technical_error'].splitlines()[-1]
    ledger.append([dict(evaluation_id='semantic-step-gate-20261118-expert',name='语义步骤切换器专家回放',
                        status=verdict,seed='固定首十场',data_change='真实双指接触、相对高度和逐动作语义步骤切换',
                        eval_machine=report['hostname'],eval_batch='semantic_gate_v1_expert',eval_set_n=counts,
                        sources=[str(p)],whole=counts,verdict=verdict+reason,observed_utc=report['utc'])])
    marker = '<!-- gpt-semantic-step-expert-'+verdict.lower()+'-20261118 -->'
    with (E/'docs/G4_PROGRESS.md').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        if marker not in f.read():
            f.write(f"\n## 语义步骤切换器专家回放 {verdict}\n{marker}\n\n{counts}{reason}。逐动作判定、旧轨迹复判和模型派工见 docs/SEMANTIC_STEP_GATE_20261118.md。\n")


def record_finished(report):
    from suite import MODELS, TASKS, atomic
    rows = report['rows']
    from rgb_order import DIRECTIONAL
    groups = {
        'legacy_first_grasp':[r for r in rows if r['condition']=='reorder_contact_v2'],
        'goalstep':[r for r in rows if r['condition']=='goalstep'],
        'confirmed_reorder':[r for r in rows if r['condition'] in ('reorder',DIRECTIONAL) and 'changed_success' in r],
        'taskcmd50':[r for r in rows if r['condition']=='taskcmd']}
    bell = report.get('bell_expert', {})
    bell_excluded = []
    if bell.get('status') in ('FAIL','ERROR'):
        goal = groups.pop('goalstep')
        main = [r for r in goal if r['task'] != 'click_bell']
        expected = {(m,t) for m in MODELS[1:] for t in TASKS if t != 'click_bell'}
        if {(r['model'],r['task']) for r in main} != expected or len(main) != len(expected):
            raise ValueError('Incomplete four-task goalstep cell list')
        bell_excluded = [dict(model=r['model'],task=r['task'],completed=r['completed'],planned=r['planned'],
                              status='EXCLUDED_BELL_EXPERT') for r in goal if r['task']=='click_bell']
        if {r['model'] for r in bell_excluded} != set(MODELS[1:]) or len(bell_excluded) != len(MODELS[1:]):
            raise ValueError('Missing bell model exclusions')
        groups['goalstep_four_tasks'] = main
    for group, selected in groups.items():
        done = OUT/(group+'.REGISTERED.json')
        if done.exists() or not selected or any(r['completed']!=r['planned'] for r in selected):
            continue
        snapshot = OUT/(group+'.FINAL.json')
        if not snapshot.exists():
            keys = {(r['condition'],r['task']) for r in selected}
            result = dict(utc=report['utc'], rows=selected, comparisons=[
                c for c in report['comparisons'] if (c['condition'],c['task']) in keys])
            if group == 'goalstep_four_tasks':
                result.update(excluded=bell_excluded, bell_expert={name:bell[name] for name in
                              ('status','passed','attempted','required','utc','first_failure','error') if name in bell},
                              bell_expert_source=str(OUT/'BELL_EXPERT_ACCEPTANCE.json'),
                              interaction_goalstep_minus_taskcmd=[item for item in report['interaction_goalstep_minus_taskcmd']
                                                                  if item['task'] != 'click_bell'])
            elif group in ('goalstep','taskcmd50'):
                result['interaction_goalstep_minus_taskcmd'] = report['interaction_goalstep_minus_taskcmd']
            atomic(snapshot,result)
        sys.path.insert(0,str(E/'eval'))
        import results_ledger_20261030 as ledger
        inputs = [dict(evaluation_id=f"semantic-20261118-{r['condition']}-{r['model']}-{r['task']}",
                       name=f"{r['condition']} {r['model']} {r['task']}",status='COMPLETE',seed='r0',
                       eval_machine='A100-2',eval_batch=group,eval_set_n=f"{r['completed']}/50",
                       data_change=r['condition'],sources=[str(snapshot)],
                       whole={k:r[k] for k in ('official','first_grasp','changed_success','default_success','grasp_compliant','planned_grasp_events') if k in r},
                       verdict='旧批只计 first_grasp，changed_success 旧切换器无效' if group=='legacy_first_grasp' else '语义门限与同场景配对报告见总表',
                       observed_utc=report['utc']) for r in selected]
        ledger.append(inputs)
        marker = '<!-- gpt-semantic-final-'+group+'-20261118 -->'
        with (E/'docs/G4_PROGRESS.md').open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.seek(0)
            if marker not in f.read():
                excluded = ''
                if group == 'goalstep_four_tasks':
                    counts = '、'.join(f"{row['model']} {row['task']} 已测 {row['completed']}/{row['planned']}"
                                      for row in bell_excluded)
                    excluded = (f"按铃专家验收 {bell['status']}，通过 {bell.get('passed',0)}/{bell.get('attempted',0)} 场。"
                                f"已排除两格：{counts}。")
                f.write(f"\n## {group} 全部完成\n{marker}\n\n{len(selected)} 格，每格 50 场。{excluded}逐任务数字、配对区间和步骤停留分布见 docs/SEMANTIC_STEP_GATE_20261118.md。\n")
        atomic(done,dict(utc=now(),snapshot=str(snapshot)))

if __name__=='__main__':
    record()
