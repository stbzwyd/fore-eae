"""Register five existing checkpoint probes, without simulation or new training."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/selectivity_20261110'
def read(p):return json.loads(p.read_text())
def freeze(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==d,'Existing registration differs; preserve it'
 else:p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 models=read(H/'MODELS.json');plan=read(H/'PLAN.json');panel=H/'PANEL.json';sha=hashlib.sha256(panel.read_bytes()).hexdigest()
 assert plan['panel_sha256']==sha and plan['samples']>0
 jobs=[]
 for i,(role,m) in enumerate(models.items()):
  cp=Path(m['a100_checkpoint']);assert (cp/'params/_METADATA').is_file() and (cp/'assets').is_dir()
  name='selectivity1110_'+role;out=W/'results'/role;dpath=W/'descriptors'/(name+'.json')
  d=dict(name=name,role=role,checkpoint=str(cp),model_service=m['service'],panel=str(panel),panel_sha256=sha,
   purpose='Offline command sensitivity near step boundaries versus mid-step; core proxy only, no rollout or held8 inference',
   out=str(out),summary=str(out/'summary.json'),coverage_group='SELECTIVITY',coverage_panel='core_boundary_proxy',port_base=56100)
  freeze(dpath,d)
  jobs.append(dict(name=name,model=role,group='SELECTIVITY',panel='core_boundary_proxy',checkpoint=str(cp),
   descriptor=str(dpath),summary=d['summary'],priority=[9,i],requires_verified_return=False,
   command=['/usr/bin/python3','-B',str(H/'launch_job.py'),'--job',str(dpath),'--gpu','{gpu}'],purpose=d['purpose']))
 freeze(W/'MANIFEST.json',dict(status='REGISTERED',jobs=jobs,counts={'registered':5},
  policy='A100 only; after all ready coverage, closed-loop, s43 and IOQ work; one probe per host',
  panel=str(panel),panel_sha256=sha,samples=plan['samples'],held8='NOT_THIS_PANEL_INPUT_MISSING_RGB',no_new_training=True))
 print(json.dumps({'registered':len(jobs),'samples':plan['samples'],'manifest':str(W/'MANIFEST.json')}))
if __name__=='__main__':main()
