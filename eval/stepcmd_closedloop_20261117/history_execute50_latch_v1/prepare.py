from closed_common import *
old=read(E/'validation/sibling_swap_probe_20261116/PANEL.json')
cp=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_eval_contract.json';contract=read(cp)
models={m:{k:old['models'][m][k] for k in ['checkpoint','interface']} for m in MODELS}
d=dict(authorization='claude-stepcmd-closedloop-20261117',tasks=TASKS,models=models,scenes={t:[dict(task=t,**x) for x in contract['panels'][t]['scenes'][:50]] for t in TASKS},historical_contract=str(cp),historical_contract_sha256=sha(cp),execute=50,denoise=10,conditions=['taskcmd','stepcmd'],expected=1500,expert_gate=45,taskcmd_agreement_gate=.85)
p=W/'PANEL.json'
if p.exists():assert read(p)==d
else:atomic(p,d)
print('PANEL_FROZEN',d['expected'])
