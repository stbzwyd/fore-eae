"""CPU tests: exact coverage and worker identity errors stop automatic packing."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('finisher',ROOT/'training/motion_pair_finisher.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='motion_finisher_',dir=ROOT/'scratch');self.base=Path(self.tmp.name)
        candidates=[dict(pair_id='pair'+str(i),motion_type='grasp_to_push') for i in range(229)]
        self.plan_path=self.base/'plan.json';self.plan_path.write_text(json.dumps(dict(candidates=candidates)))
        paths=[]
        for i in range(229):
            p=self.base/'source'/('pair'+str(i));p.mkdir(parents=True)
            path=p/'pair_result.json';path.write_text(json.dumps(dict(pair_id='pair'+str(i),task='synthetic',episode=i,seed=200000+i,split='train',pair_valid=False,generator_sha256='synthetic')));paths.append(path)
        worker=self.base/'worker';worker.mkdir()
        for p in paths[5:]:
            target=worker/p.parent.name;target.mkdir();(target/'pair_result.json').write_bytes(p.read_bytes())
        self.plan=dict(plan_path=str(self.plan_path),anchor_receipts=list(map(str,paths[:5])),jobs=[dict(out=str(worker),expected=224,pair_ids=['pair'+str(i) for i in range(5,229)])],prior_implementation_error_audit='synthetic-history-preserved')
        self.rows=[dict(summary=dict(pairs=224))]
    def tearDown(self):self.tmp.cleanup()
    def test_index_exactly_covers_every_candidate_but_never_claims_positive(self):
        run=self.base/'new';run.mkdir();index=m.collect_index(self.plan,self.rows,run)
        self.assertEqual(len(list(index.glob('*/pair_result.json'))),229)
        coverage=m.load(run/'coverage.json');self.assertEqual(coverage['unique_candidates'],229)
        self.assertTrue(all(not r['generator_reported_pair_valid'] for r in coverage['receipts']))
    def test_truncated_worker_summary_stops_before_index(self):
        run=self.base/'bad';run.mkdir();self.rows[0]['summary']['pairs']=223
        with self.assertRaisesRegex(AssertionError,'complete coverage'):m.collect_index(self.plan,self.rows,run)
        self.assertFalse((run/'receipts').exists())
    def test_duplicate_or_wrong_assignment_cannot_enter_dataset(self):
        run=self.base/'bad';run.mkdir();p=Path(self.plan['jobs'][0]['out'])/'pair5/pair_result.json';d=m.load(p);d['pair_id']='pair6';p.write_text(json.dumps(d))
        with self.assertRaisesRegex(AssertionError,'identities differ'):m.collect_index(self.plan,self.rows,run)
    def test_dead_or_reused_process_does_not_count_live(self):
        self.assertFalse(m.live(dict(pid=99999999,start_ticks=0)))


if __name__=='__main__':unittest.main(verbosity=2)
