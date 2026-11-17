from reorder_common import *
p=read(PRIOR/'PANEL.json');c=read(p['historical_contract'])
plan=dict(authorization='claude-reorder-closedloop-20261117',status='WAIT_PRIOR_1500',depends_on=str(PRIOR/'STATUS.json'),tasks=TASKS,models=p['models'],scenes={t:[dict(task=t,**x) for x in c['panels'][t]['scenes'][:50]] for t in TASKS},execute_steps=50,denoise_steps=10,replicate=0,maximum_policy_episodes=600,selection='ep0-49: retain expert-feasible scenes only; report actual N; no substitutions outside matched original panel',permutation={'block1':'block3','block2':'block2','block3':'block1'},original_stepcmd_control={'available_tasks':TASKS[:3],'missing_tasks':['handover_block'],'missing_reason':'handover_block is not in the approved 1500; do not invent or add original rollouts'},success='semantic sequence goal separate from step switch; original goal reported independently',no_training=True)
path=W/'PLAN.json'
if path.exists():assert read(path)==plan
else:atomic(path,plan)
print('REGISTERED',plan['maximum_policy_episodes'],'WAIT_PRIOR_1500')
