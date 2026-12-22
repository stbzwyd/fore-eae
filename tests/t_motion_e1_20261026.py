import copy
from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eval'))
import motion_e1_20261026 as m

class Tests(unittest.TestCase):
    def spec(self):
        e=m.bindings(43)['candidate_r1']
        return e,dict(name=e['run'],arm='fixed',execute=25,variant='check',replicate=1,episodes=list(range(20)),tasks=list(m.core.TASKS),checkpoint='/E/checkpoints/'+e['experiment']+'/5000')
    def test_exact_candidate43_rep1(self):e,s=self.spec();m.validate_spec(s,e)
    def test_cross_seed_control_or_rep_rejected(self):
        e,s=self.spec()
        for key,value in [('replicate',0),('checkpoint','/E/checkpoints/motion_data_v2_control_s43/5000'),('episodes',list(range(20,40))),('execute',10)]:
            t=copy.deepcopy(s);t[key]=value
            with self.assertRaises(m.core.Review):m.validate_spec(t,e)
    def test_missing_either_seed_not_noninferiority(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=m.assess(Path(tmp));self.assertEqual(r['status'],'WAITING_DATA');self.assertNotIn('both_seeds_support_5pp_noninferiority',r)
if __name__=='__main__':unittest.main()
