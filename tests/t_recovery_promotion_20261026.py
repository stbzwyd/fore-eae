"""CPU-only promotion safety and crash/idempotency tests; tiny fake weights."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import recovery_promotion_20261026 as p


class Promotion(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'validation/recovery_20261026')
        self.root = Path(self.temp.name)
        self.payload = self.root / 'stage/payload'
        self.nfs = self.root / 'nfs'; self.nfs.mkdir()
        self.state = self.root / 'state'; self.state.mkdir()
        self.target = self.root / 'ckpt/5000'
        self.exp = p.ORDER[0]
        files = []
        for name, data in [('params/weights', b'fake-parameters-1234'), ('assets/norm.json', b'{"x": 1}')]:
            f = self.payload / name; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(data)
            files.append(dict(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.manifest = dict(schema_version=1, exp=self.exp, files=files, total_bytes=sum(row['size'] for row in files))
        self.raw = (json.dumps(self.manifest, indent=2) + '\n').encode()
        self.sha = hashlib.sha256(self.raw).hexdigest()
        self.manifest_path = self.root / 'input.json'; self.manifest_path.write_bytes(self.raw)

    def tearDown(self):
        self.temp.cleanup()

    def install(self):
        return p.install_payload(self.payload, self.target, self.manifest, self.sha, self.state,
                                 lambda **kw: None, floor=0, nfs=self.nfs)

    def archive(self):
        self.install()
        done = p.package(self.target, self.nfs, self.raw, self.manifest, self.sha, self.state,
                         lambda **kw: None, floor=0)
        return Path(done['archive']), done

    def test_pinned_manifest_exact_bytes_and_wrong_hash(self):
        raw, manifest = p.manifest_bytes(self.manifest_path, self.sha, self.exp)
        self.assertEqual(raw, self.raw); self.assertEqual(manifest, self.manifest)
        with self.assertRaises(p.Invalid):
            p.manifest_bytes(self.manifest_path, '0' * 64, self.exp)

    def test_empty_manifest_rejected(self):
        value = dict(self.manifest, files=[], total_bytes=0); raw = json.dumps(value).encode()
        self.manifest_path.write_bytes(raw)
        with self.assertRaises(p.Invalid):
            p.manifest_bytes(self.manifest_path, hashlib.sha256(raw).hexdigest(), self.exp)

    def test_manifest_traversal_and_duplicate_rejected(self):
        for path in ['../outside', '/tmp/outside', 'params/../outside', 'params//same', 'params/./same']:
            with self.assertRaises(p.Invalid): p.relative(path)
        value = copy.deepcopy(self.manifest); value['files'].append(value['files'][0]); raw = json.dumps(value).encode()
        self.manifest_path.write_bytes(raw)
        with self.assertRaises(p.Invalid): p.manifest_bytes(self.manifest_path, hashlib.sha256(raw).hexdigest(), self.exp)

    def test_bad_source_sha_no_canonical_target(self):
        (self.payload / 'params/weights').write_bytes(b'wrong')
        with self.assertRaises(p.Invalid): self.install()
        self.assertFalse(self.target.exists())

    def test_existing_valid_target_adopted_without_mutation(self):
        self.install(); before = p.stat_identity(self.target / 'params/weights'); self.install()
        self.assertEqual(before, p.stat_identity(self.target / 'params/weights'))

    def test_existing_bad_target_preserved(self):
        self.install(); f = self.target / 'params/weights'; f.write_bytes(b'bad-existing')
        with self.assertRaises(p.Invalid): self.install()
        self.assertEqual(f.read_bytes(), b'bad-existing')

    def test_atomic_no_replace_even_empty_target(self):
        first = self.root / 'first'; second = self.root / 'second'; first.mkdir(); second.mkdir()
        with self.assertRaises(FileExistsError): p.rename_noreplace(first, second)
        self.assertTrue(first.exists()); self.assertTrue(second.exists())

    def test_empty_proof_rejected(self):
        with self.assertRaises(p.Invalid):
            p.publish_proof(self.target, self.state, self.raw, self.manifest, self.sha, [], {})

    def test_proof_matches_recovery_admission_contract_and_mutation_rejected(self):
        rows = self.install(); proof_root = self.state / 'checkpoints'
        proof = p.publish_proof(self.target, proof_root, self.raw, self.manifest, self.sha, rows, {})
        self.assertEqual((proof_root / (self.exp + '.manifest.json')).read_bytes(), self.raw)
        self.assertEqual(proof['files_verified'], 2)
        self.assertTrue(p.proof_unchanged(proof_root / (self.exp + '.json'), self.manifest, self.sha))
        self.assertEqual(p.publish_proof(self.target, proof_root, self.raw, self.manifest, self.sha, rows, {}), proof)
        (self.target / 'params/weights').write_bytes(b'changed-after-promotion')
        with self.assertRaises(p.Invalid): p.proof_unchanged(proof_root / (self.exp + '.json'), self.manifest, self.sha)

    def test_valid_package_import_and_idempotent_existing(self):
        archive, done = self.archive(); target = self.root / 'imported/5000'
        files = p.import_package(archive, done, target, self.raw, self.manifest, self.sha, self.state,
                                 lambda **kw: None, floor=0)
        self.assertEqual(len(files), 2)
        p.import_package(archive, done, target, self.raw, self.manifest, self.sha, self.state,
                         lambda **kw: None, floor=0)
        self.assertTrue(archive.exists()); self.assertTrue(Path(str(archive) + '.done.json').exists())

    def test_duplicate_producer_lock_prevents_second_writer(self):
        self.install()
        lock = self.nfs / ('.recovery_20261026_' + self.exp + '.producer.lock')
        with p.locked(lock):
            with self.assertRaises(BlockingIOError):
                p.package(self.target, self.nfs, self.raw, self.manifest, self.sha, self.state,
                          lambda **kw: None, floor=0)
        self.assertFalse(list(self.nfs.glob('*.tar')))

    def test_incomplete_archive_part_preserved(self):
        self.install(); part = self.nfs / ('recovery_20261026_' + self.exp + '.tar.part'); part.write_bytes(b'interrupted-evidence')
        self.archive(); saved = list(self.nfs.glob('*.preserved_*'))
        self.assertEqual(len(saved), 1); self.assertEqual(saved[0].read_bytes(), b'interrupted-evidence')

    def test_archive_after_final_rename_before_done_recovers(self):
        archive, done = self.archive(); Path(str(archive) + '.done.json').unlink()
        before = p.stat_identity(archive); self.archive(); self.assertEqual(before, p.stat_identity(archive))

    def malicious_archive(self, name=None, data=None, symlink=False):
        archive = self.root / 'bad.tar'
        with tarfile.open(archive, 'w') as tar:
            info = tarfile.TarInfo('manifest.json'); info.size = len(self.raw); tar.addfile(info, io.BytesIO(self.raw))
            for i, row in enumerate(self.manifest['files']):
                body = (self.payload / row['path']).read_bytes() if data is None or i else data
                info = tarfile.TarInfo(name if i == 0 and name else 'payload/' + row['path'])
                if symlink and i == 0: info.type = tarfile.SYMTYPE; info.linkname = '/tmp/escaped'; tar.addfile(info)
                else: info.size = len(body); tar.addfile(info, io.BytesIO(body))
        return archive

    def test_archive_traversal_rejected_without_external_write(self):
        archive = self.malicious_archive(name='../../escaped')
        with self.assertRaises(p.Invalid): p.validate_archive(archive, self.raw, self.manifest, self.root / 'partial')
        self.assertFalse((self.root / 'escaped').exists())

    def test_archive_symlink_rejected(self):
        with self.assertRaises(p.Invalid): p.validate_archive(self.malicious_archive(symlink=True), self.raw, self.manifest)

    def test_archive_bad_sha_same_size_rejected(self):
        body = b'x' * self.manifest['files'][0]['size']
        with self.assertRaises(p.Invalid): p.validate_archive(self.malicious_archive(data=body), self.raw, self.manifest)

    def test_archive_wrong_embedded_manifest_rejected(self):
        archive, _ = self.archive()
        with self.assertRaises(p.Invalid): p.validate_archive(archive, self.raw + b' ', self.manifest)

    def test_stage_marker_full_inventory_not_just_ok(self):
        marker = self.payload.parent / 'MANIFEST_VERIFIED.json'
        self.assertFalse(p.stage_verified(self.payload.parent, self.manifest, self.sha))
        value = dict(ok=True, exp=self.exp, manifest_sha256=self.sha, payload=str(self.payload),
                     total_bytes=self.manifest['total_bytes'], files=[dict(row, ok=True) for row in self.manifest['files']])
        marker.write_text(json.dumps(value)); self.assertTrue(p.stage_verified(self.payload.parent, self.manifest, self.sha))
        value['files'] = []; marker.write_text(json.dumps(value))
        with self.assertRaises(p.Invalid): p.stage_verified(self.payload.parent, self.manifest, self.sha)

    def test_disk_floor_rejected_without_allocating(self):
        with self.assertRaises(p.DiskPressure): p.check_space(self.root, self.nfs, floor=10**30)

    def test_import_interrupted_owned_temp_kept_as_evidence(self):
        archive, done = self.archive(); target = self.root / 'imported/5000'
        partial = target.parent / ('.5000.import_' + self.sha[:16] + '.partial')
        f = partial / ('params/weights.importing_' + 'a'*32); f.parent.mkdir(parents=True); f.write_bytes(b'partial-evidence')
        p.import_package(archive, done, target, self.raw, self.manifest, self.sha, self.state,
                         lambda **kw: None, floor=0)
        evidence = list((self.state / 'evidence').glob('interrupted_owned_import_*'))
        self.assertEqual(len(evidence), 1); self.assertEqual(evidence[0].read_bytes(), b'partial-evidence')


if __name__ == '__main__':
    unittest.main()
