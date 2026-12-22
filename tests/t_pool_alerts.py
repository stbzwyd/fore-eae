import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eval'))
from g4_pool_monitor import pool_alerts,due_acceptances

class Tests(unittest.TestCase):
    def test_stale_boundary(self):
        self.assertEqual(pool_alerts({'time':0},1200),[])
        self.assertEqual(len(pool_alerts({'time':0},1201)),1)
    def test_idle_requires_work(self):
        h={'time':1900,'pending_count':0,'nodes':[{'name':'h20-4','gpus':[{'index':0,'idle':True,'idle_since':0}]}]}
        self.assertEqual(pool_alerts(h,1900),[])
        h['pending_count']=1
        self.assertEqual(len(pool_alerts(h,1900)),1)
    def test_busy_foreign_card_not_idle(self):
        self.assertEqual(pool_alerts({'time':2000,'pending_count':1,'nodes':[{'name':'h20-3','gpus':[{'index':0,'idle':False,'idle_since':0}]}]},2000),[])
    def test_exact_idle_boundary(self):
        h={'time':1800,'pending_count':2,'nodes':[{'name':'h20-4','gpus':[{'index':0,'idle':True,'idle_since':0}]}]}
        self.assertEqual(pool_alerts(h,1800),[])
    def test_missing_status_not_invented(self):
        self.assertEqual(pool_alerts(None,2000),[])
    def test_one_hour_acceptance_is_not_early(self):
        h={'started_utc':100,'max_idle_seconds_observed':0}
        self.assertEqual(due_acceptances('/does-not-exist',h,3699),[])
        self.assertEqual(due_acceptances('/does-not-exist',h,3700)[0][1]['status'],'PASS')
    def test_earlier_idle_violation_cannot_be_hidden_by_current_busy(self):
        h={'started_utc':100,'max_idle_seconds_observed':1801,'pending_count':0}
        self.assertEqual(due_acceptances('/does-not-exist',h,3700)[0][1]['status'],'FAIL')

if __name__=='__main__':unittest.main()
