"""Render already-frozen CPU statistics with the existing plotting environment."""
from pathlib import Path
import json,numpy as np
HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/n).read_text())
def write(n,d):(HERE/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
d=read('FOLLOW_EXECUTION_DATA.json');utc=d['utc'];xy=d['models'];MODELS=list(xy)
curve=read('TRAINING_CURVE.json')['models'];step=read('HELD8_STEP_VS_B0.json')['replicates'];panels=read('HELD8_PANELS.json')['replicates'];meta=read('INPUT_STATUS.json')['models']
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8,5.8));colors={'plain':'#d97924','bn':'#2678b2'}
for i,(m,p) in enumerate(xy.items()):
 if not p['complete_point']:continue
 x,y=p['follow'],p['core'];color=colors['bn' if m.startswith('bn') else 'plain']
 ax.errorbar(x['mean']*100,y['mean']*100,xerr=np.array([[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]])*100,yerr=np.array([[y['mean']-y['ci95'][0]],[y['ci95'][1]-y['mean']]])*100,fmt='o',color=color,capsize=3,alpha=.85)
 ax.annotate(m,(x['mean']*100,y['mean']*100),xytext=(6,6 if m!='plain16' else -14),textcoords='offset points')
ax.set(xlabel='Held8 pooled arm + object + push follow (%)',ylabel='Core160 whole-task success (%)',title='Matched scientific panels: follow versus execution\nNot the official RoboTwin benchmark; training seed42')
ax.grid(alpha=.2);fig.text(.1,.015,'Scene-bootstrap95% CIs. Push dominates pooled rows; panel-specific effects must also be reported.\nMissing core/held8 results (including B0) are NA and excluded from the plot.',fontsize=8)
fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(HERE/'FOLLOW_EXECUTION.svg');fig.savefig(HERE/'FOLLOW_EXECUTION.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,4.8))
for prefix,color,label in [('P','#d97924','Plain'),('bn','#2678b2','Dual-route bottleneck')]:
 rr=sorted([v for k,v in curve.items() if k.startswith(prefix)],key=lambda z:z['main_step']);x=np.array([d['main_step'] for d in rr]);y=np.array([d['successes']/160 for d in rr]);lo=np.array([d['ci95'][0] for d in rr]);hi=np.array([d['ci95'][1] for d in rr]);ax.errorbar(x,y*100,yerr=np.array([y-lo,hi-y])*100,marker='o',label=label,color=color,capsize=3)
 for xx,yy,d in zip(x,y,rr):ax.annotate(f"{d['successes']}/160",(xx,yy*100),xytext=(5,5),textcoords='offset points')
ax.set(xlabel='Main-stage updates (+1000 warmup-stage updates)',ylabel='Core160 whole-task success (%)',title='Training-duration comparison on a fixed matched panel\nNot the official RoboTwin benchmark; seed42');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(HERE/'TRAINING_CURVE.svg');fig.savefig(HERE/'TRAINING_CURVE.png',dpi=150);plt.close(fig)
write('CPU_CHECK.json',dict(utc=utc,checks=dict(original_step820=all(v['n']==820 for v in step.values()),follow_denominators=all([d['arm']['n'],d['object']['n'],d['push']['n']]==[73,78,220] for d in panels.values()),b0core_not_invented=xy['B0']['core'] is None,partial_models_not_full_points=all(not xy[m]['complete_point'] for m in MODELS if not meta[m]['complete'])),no_gpu=True))
print('COMPLETE',json.dumps({m:{'x':p['follow']['mean'] if p['follow'] else None,'y':p['core']['mean'] if p['core'] else None} for m,p in xy.items()}),flush=True)
