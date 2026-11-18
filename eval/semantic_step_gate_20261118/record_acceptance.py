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
if __name__=='__main__':
    record()
