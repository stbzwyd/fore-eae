import copy,hashlib,json,unittest
from pathlib import Path
import report_select as r
D=Path(__file__).resolve().parent
class SelectionTests(unittest.TestCase):
 def example(self):
  names=['base','g125','g150','g200'];scales=[1,1.25,1.5,2];e={'panels':{'arm':{'n':100,'successes':dict(zip(names,[80,90,90,100]))},'grasp_push':{'n':170,'successes':dict(zip(names,[60,70,70,90]))}}};w={'n':160,'successes':dict(zip(names,[112,104,104,103])),'delta_vs_first':dict(zip(names,[0,-.05,-.05,-.05625]))};return e,w,names,scales
 def test_boundary_and_tie(self):
  e,w,n,s=self.example();d=r.selection_from_reports(e,w,n,s);self.assertEqual(d['winner']['scale'],1.25);self.assertFalse(d['candidates'][3]['eligible'])
 def test_no_eligible(self):
  e,w,n,s=self.example();w['delta_vs_first']={x:-.050001 for x in n};self.assertEqual(r.selection_from_reports(e,w,n,s)['status'],'NO_ELIGIBLE')
 def test_select_best_eligible(self):
  e,w,n,s=self.example();w['delta_vs_first']['g200']=0;self.assertEqual(r.selection_from_reports(e,w,n,s)['winner']['scale'],2)
 def test_no_baseline_selection(self):
  e,w,n,s=self.example();e['panels']['arm']['successes']['base']=10000;self.assertEqual(r.selection_from_reports(e,w,n,s)['winner']['scale'],1.25)
 def test_phase2_pairs_and_inputs(self):
  base=json.loads((D/'REGISTRY.json').read_text())['jobs'];d={'status':'SELECTED','winner':{'scale':1.25}};jobs=r.make_phase2('fm42',d,base);self.assertEqual(len(jobs),4);self.assertEqual(len({j['name'] for j in jobs}),4)
  for j in jobs:
   self.assertEqual(j['machine'],'h20-4');self.assertEqual(j['batch_id'],'h20_cfgscan_20261031_v1');self.assertEqual(j['episodes'],list(range(20)) if j['kind']=='e0' else list(range(20,40)));self.assertEqual(j['replicate'],1 if j['kind']=='e0' else 0);self.assertEqual(j['guidance_scale'] in (1.,1.25),True)
 def test_no_phase2_without_eligible(self):self.assertEqual(r.make_phase2('fm42',{'status':'NO_ELIGIBLE'},[]),[])
 def test_cluster_noise_not_independent(self):
  import e0_v11 as e0
  keys=[('task',0,0,'motion',0),('task',0,0,'motion',1),('task',1,0,'motion',0),('task',1,0,'motion',1)];arms=[{k:{'v':i%2==0} for i,k in enumerate(keys)},{k:{'v':True} for k in keys}];s=e0.paired_stats(keys,arms,lambda r:r['v']);self.assertEqual(s['n'],4);self.assertEqual(s['n_scenes'],2)
if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SelectionTests))
 if not result.wasSuccessful():raise SystemExit(1)
 receipt={'status':'PASS_CPU_ONLY','tests':result.testsRun,'checks':['-5pp boundary eligible','tie weaker','best eligible only','baseline not candidate','no eligible','phase2 paired noise and scene panels','noise reps clustered by original scene'],'source_sha256':{str(D/n):hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['report_select.py','report_keeper.py','controller_r2.py','launch_h204_r2.py','runner_r2.py']}}
 with (D/'REPORT_CPU_ACCEPTANCE.json').open('x') as f:json.dump(receipt,f,indent=2)
