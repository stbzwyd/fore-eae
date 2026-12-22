import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('cf_import',HERE/'training/import_cf_archive.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def stream(entries):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as archive:
        for name,value,kind in entries:
            row=tarfile.TarInfo(name);row.size=len(value)
            if kind=='symlink':row.type=tarfile.SYMTYPE;row.linkname='/tmp/outside';row.size=0;archive.addfile(row)
            else:archive.addfile(row,io.BytesIO(value))
    out.seek(0);return out


class Tests(unittest.TestCase):
    def setUp(self):
        self.data={n:n.encode() for n in m.NAMES}
        self.expected={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in self.data.items()}
    def run_extract(self,entries):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m.extract_verified(stream(entries),p,self.expected)
            self.assertEqual({x.name:x.read_bytes() for x in p.iterdir()},self.data)
    def test_exact_four_members_roundtrip(self):self.run_extract([(n,v,'file') for n,v in self.data.items()])
    def test_traversal_rejected_before_creating_outside_file(self):
        with self.assertRaises(AssertionError):self.run_extract([('../outside',b'x','file')])
    def test_symbolic_link_rejected(self):
        with self.assertRaises(AssertionError):self.run_extract([('images.npy',b'','symlink')])
    def test_duplicate_members_rejected(self):
        entries=[(n,v,'file') for n,v in self.data.items()];entries.append(entries[0])
        with self.assertRaises(AssertionError):self.run_extract(entries)
    def test_missing_member_rejected(self):
        with self.assertRaises(AssertionError):self.run_extract([(n,v,'file') for n,v in list(self.data.items())[:-1]])
    def test_wrong_same_length_bytes_rejected(self):
        entries=[(n,v,'file') for n,v in self.data.items()];n,v,k=entries[0];entries[0]=(n,b'x'*len(v),k)
        with self.assertRaises(AssertionError):self.run_extract(entries)
    def test_declared_length_mismatch_rejected(self):
        entries=[(n,v+b'x','file') for n,v in self.data.items()]
        with self.assertRaises(AssertionError):self.run_extract(entries)


if __name__=='__main__':unittest.main(verbosity=2)
