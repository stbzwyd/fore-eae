"""CPU regressions for the real hammer geometry bug and disjoint shard assignment."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import t_cf_motion_expert as fixtures

spec=importlib.util.spec_from_file_location('motion_push_v2',ROOT/'eval/cf_motion_expert_push_v2.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    setUp=fixtures.Tests.setUp
    tearDown=fixtures.Tests.tearDown
    def test_real_failed_hammer_geometry_treats_table_as_support(self):
        old=ROOT/'eval/results/motion_push_batch_20261026T064518Z/motion_5f95b16b88ca61b89d7c7299/pair_result.json'
        receipt=json.loads(old.read_text());start=receipt['branches']['alternative']['initial_state']
        with self.assertRaisesRegex(ValueError,'No conservative'):fixtures.m.push_direction(start,'hammer')
        direction=m.push_direction(start,'hammer')
        self.assertIn(direction,((1.,0.),(-1.,0.),(0.,1.),(0.,-1.)))
        self.assertEqual(start,receipt['branches']['alternative']['initial_state'])
    def test_real_tabletop_objects_are_still_obstacles(self):
        start=fixtures.state();start['objects']={'target':[0.,0.,.76,1.,0.,0.,0.],**{str(i):[x,y,.76,1.,0.,0.,0.] for i,(x,y) in enumerate(((.02,0.),(-.02,0.),(0.,.02),(0.,-.02)))}}
        with self.assertRaisesRegex(ValueError,'No conservative'):m.push_direction(start,'target')
    def test_dryrun_shards_disjoint_and_cover_all_without_simulator(self):
        candidates=[]
        for i in range(6):
            c=copy.deepcopy(self.c);c['pair_id']='synthetic_pair_'+str(i);candidates.append(c)
        self.plan.write_text(json.dumps(dict(protocol='motion_pair_plan_v2_push',candidates=candidates)))
        outputs=[]
        for shard in range(3):
            r=subprocess.run([sys.executable,'-B',str(ROOT/'eval/cf_motion_expert_push_v2.py'),'--plan',str(self.plan),'--shard',str(shard),'--num-shards','3'],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);d=json.loads(r.stdout);self.assertEqual(d['status'],'DRY_RUN')
            outputs.append({c['pair_id'] for c in d['candidates']})
        self.assertEqual(set.union(*outputs),{c['pair_id'] for c in candidates})
        self.assertTrue(all(not outputs[i]&outputs[j] for i in range(3) for j in range(i)))


if __name__=='__main__':unittest.main(verbosity=2)
