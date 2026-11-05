"""Matched original-task success under language interventions; no new judging."""
import argparse
import datetime as dt
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REGISTRY=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/blind_prompt_20261105/REGISTRY_READY.json')


def read(p):return json.loads(p.read_text()) if p.exists() else {}
def rows(root):
    return {(r['task'],r['episode']):r for p in Path(root).glob('*/episode*/result.json')
            if (r:=read(p)).get('complete') is True}
def comparison(a,b,keys):
    n=len(keys);sa=sum(bool(a[k]['success']) for k in keys);sb=sum(bool(b[k]['success']) for k in keys)
    wins=sum(bool(b[k]['success']) and not a[k]['success'] for k in keys);losses=sum(not b[k]['success'] and bool(a[k]['success']) for k in keys)
    return dict(n=n,original_successes=sa,intervention_successes=sb,retained_success_ratio=sb/sa if sa else None,
        delta_pp=100*(sb-sa)/n if n else None,wins=wins,losses=losses)


def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    reg=read(REGISTRY);state=read(a.state);report=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),models={})
    lines=['# 空指令/错指令整任务对照','', '所有成功均按原任务目标判定；这里测指令依赖，不把错指令导致失败等同于正确执行了另一条指令。','', '|模型|共同场景|原指令|空指令|错指令|空/原|错/原|','|---|---:|---:|---:|---:|---:|---:|']
    details=[]
    for model in ('ctrl42','fm42','bottleneck42','bottleneck43'):
        jobs={j['condition']:j for j in reg['jobs'] if j['model']==model};data={}
        for cond,job in jobs.items():
            rec=state.get('jobs',{}).get(job['name'],{});data[cond]=rows(rec.get('actual_out',job['out']))
        keys=sorted(set.intersection(*(set(v) for v in data.values())))
        for k in keys:
            for field in ('seed','language','execute','replicate','variant'):
                if len({json.dumps(v[k].get(field),sort_keys=True) for v in data.values()})!=1:raise ValueError('Protocol mismatch '+str((k,field)))
        stats={cond:comparison(data['original'],data[cond],keys) for cond in ('empty','wrong')}
        bytask={t:{cond:comparison(data['original'],data[cond],[k for k in keys if k[0]==t]) for cond in ('empty','wrong')} for t in sorted({k[0] for k in keys})}
        report['models'][model]=dict(status='COMPLETE' if len(keys)==80 else 'PARTIAL',common_scenes=len(keys),comparisons=stats,by_task=bytask,
            recorded_scenes={c:len(v) for c,v in data.items()},original_label='B0-adapted no-CF control' if model=='ctrl42' else model)
        ratio=lambda x:'未定义（原成功0）' if x is None else f'{x:.3f}'
        lines.append(f'|{model}|{len(keys)}|{stats["empty"]["original_successes"]}|{stats["empty"]["intervention_successes"]}|{stats["wrong"]["intervention_successes"]}|{ratio(stats["empty"]["retained_success_ratio"])}|{ratio(stats["wrong"]["retained_success_ratio"])}|')
        details+=['',f'### {model} 按任务','', '|任务|场景|原|空|错|','|---|---:|---:|---:|---:|']
        for task,v in bytask.items():details.append(f'|{task}|{v["empty"]["n"]}|{v["empty"]["original_successes"]}|{v["empty"]["intervention_successes"]}|{v["wrong"]["intervention_successes"]}|')
    report['interpretation']='High retained success supports low instruction dependence on these scenes; distinguish memorization from legitimate scene priors. Wrong-prompt degradation may include off-distribution interference.'
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');a.out.with_suffix('.md').write_text('\n'.join(lines+details)+'\n')
    print(json.dumps(dict(path=str(a.out),models={k:v['status'] for k,v in report['models'].items()})))


if __name__=='__main__':main()
