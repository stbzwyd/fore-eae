"""Tiny end-to-end CPU producer/importer flow; no remote hosts or real weights."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import recovery_promotion_20261026 as p


class WatchFlow(unittest.TestCase):
    def test_full_flow_wait_promote_import_cache_and_preserve_old_evidence(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'validation/recovery_20261026') as temporary:
            base = Path(temporary); stage = base/'staging_root'; nfs = base/'nfs'; nfs.mkdir()
            h204 = base/'h204'; h203 = base/'h203'; h204.mkdir(); h203.mkdir()
            old = base/'old_inbox/weights.part'; old.parent.mkdir(); old.write_bytes(b'gateway original evidence')
            entries = []
            for exp in p.ORDER:
                payload = stage/'staging'/exp/'payload'; files = []
                for name, raw in [('params/weights', b'tiny-real-flow-fixture'), ('assets/norm.json', b'{}')]:
                    path = payload/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
                    files.append(dict(path=name,size=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
                manifest = dict(schema_version=1, exp=exp, files=files,total_bytes=sum(row['size'] for row in files))
                manifest_path = base/(exp+'.json'); manifest_path.write_text(json.dumps(manifest))
                pinned = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                entries.append(dict(exp=exp,path=str(manifest_path),sha256=pinned))
                if exp == p.ORDER[0]:
                    (payload.parent/'MANIFEST_VERIFIED.json').write_text(json.dumps(dict(
                        ok=True,exp=exp,manifest_sha256=pinned,payload=str(payload),total_bytes=manifest['total_bytes'],
                        files=[dict(row,ok=True) for row in files])))
            producer_config = dict(root=str(h204),proof_root=str(h204/'validation/recovery_20261026/checkpoints'),
                                   stage_root=str(stage),nfs_root=str(nfs),manifests=entries)
            importer_config = dict(producer_config,root=str(h203),proof_root=str(h203/'validation/recovery_20261026/checkpoints'))
            pc = base/'producer.json'; pc.write_text(json.dumps(producer_config))
            ic = base/'importer.json'; ic.write_text(json.dumps(importer_config))
            original = p.check_space
            def fixture_space(local, shared, reserve=0, floor=p.FLOOR):
                return original(local, shared, reserve=reserve, floor=0)
            p.check_space = fixture_space
            try:
                producer = p.Watcher(producer_config,'producer',h204/'state',pc)
                importer = p.Watcher(importer_config,'importer',h203/'state',ic)
                importer.once()
                self.assertTrue(all(x['status']=='WAIT_SHARED_ARCHIVE' for x in importer.state['arms'].values()))
                producer.once()
                self.assertEqual(producer.state['arms'][p.ORDER[0]]['status'],'COMPLETE')
                self.assertTrue(all(producer.state['arms'][exp]['status']=='WAIT_STAGED_VERIFICATION' for exp in p.ORDER[1:]))
                importer.once()
                self.assertEqual(importer.state['arms'][p.ORDER[0]]['status'],'COMPLETE')
                imported = h203/'checkpoints/pi05_aloha_full_base'/p.ORDER[0]/'5000'
                before = p.stat_identity(imported/'params/weights')
                producer.once(); importer.once()
                self.assertEqual(before,p.stat_identity(imported/'params/weights'))
                for host in [h203,h204]:
                    proof=json.loads((host/'validation/recovery_20261026/checkpoints'/(p.ORDER[0]+'.json')).read_text())
                    self.assertTrue(proof['verified']); self.assertEqual(proof['files_verified'],2)
                self.assertEqual(old.read_bytes(),b'gateway original evidence')
                self.assertFalse(list(base.rglob('READY')))
                self.assertEqual(len(list(nfs.glob('*.tar'))),1)
                self.assertEqual(len(list(nfs.glob('*.tar.done.json'))),1)
            finally:
                p.check_space = original


if __name__ == '__main__':
    unittest.main()
