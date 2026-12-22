"""CPU-only recovery tests: committed files stay; unverified output is retained."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('public_rebuild',ROOT/'transfers/h20_training_public_20261026/rebuild_public_base.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='base_recovery_',dir=ROOT/'scratch');self.work=Path(self.tmp.name);self.old_work,self.old_dest=m.WORK,m.DEST;m.WORK=self.work;m.DEST=self.work/'lerobot/fore/data';(m.DEST/'meta').mkdir(parents=True)
    def tearDown(self):m.WORK,m.DEST=self.old_work,self.old_dest;self.tmp.cleanup()
    def test_no_verified_episode_preserves_entire_partial_dataset(self):
        (m.DEST/'partial').write_bytes(b'kept');m.recover([]);self.assertFalse(m.DEST.exists());self.assertEqual(len(list((self.work/'attempts').glob('*/unverified_dataset/partial'))),1)
    def test_verified_parquet_preserved_and_only_next_episode_moved(self):
        data=m.DEST/'data/chunk-000';data.mkdir(parents=True);(data/'episode_000000.parquet').write_bytes(b'COMMITTED');(data/'episode_000001.parquet').write_bytes(b'PARTIAL')
        for name in m.META:(m.DEST/'meta'/name).write_text('old uncommitted metadata')
        record=dict(info=dict(total_tasks=1,total_episodes=1),episode=dict(episode_index=0),stats=dict(episode_index=0),new_task=dict(task_index=0,task='true'))
        m.recover([record]);self.assertEqual((data/'episode_000000.parquet').read_bytes(),b'COMMITTED');self.assertFalse((data/'episode_000001.parquet').exists())
        self.assertEqual(len(list((self.work/'attempts').glob('*/uncommitted/data/chunk-000/episode_000001.parquet'))),1)
        self.assertEqual(json.loads((m.DEST/'meta/info.json').read_text()),record['info'])
    def test_lastrow_reads_large_json_line_without_reordering(self):
        p=self.work/'rows.jsonl';wanted=dict(x='a'*40000);p.write_text(json.dumps(dict(old=1))+'\n'+json.dumps(wanted)+'\n');self.assertEqual(m.lastrow(p),wanted)


if __name__=='__main__':unittest.main(verbosity=2)
