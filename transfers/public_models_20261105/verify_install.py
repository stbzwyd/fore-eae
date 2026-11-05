"""Check installed physical paths and safetensors containers after download hashes passed."""
import json
from pathlib import Path
import socket
import struct

from download import atomic, utc


def verify(root):
    manifest = json.loads((root / 'MANIFEST.json').read_text())
    destination = Path(manifest['destination'])
    assert destination.resolve() == destination and not destination.is_symlink()
    models = []
    for spec in manifest['models']:
        folder = destination / spec['key']
        done = json.loads((folder / 'DOWNLOAD_COMPLETE.json').read_text())
        assert done['status'] == 'COMPLETE' and done['verified']
        assert done['revision'] == spec['revision']
        for info in spec['files']:
            file = folder / info['path']
            assert file.is_file() and not file.is_symlink()
            assert file.stat().st_size == info['size']
        assert all(not file.is_symlink() for file in folder.rglob('*'))
        tensors = []
        for file in folder.rglob('*.safetensors'):
            with file.open('rb') as stream:
                length = struct.unpack('<Q', stream.read(8))[0]
                assert 0 < length < 128 * 1024**2
                header = json.loads(stream.read(length))
            entries = [v for k, v in header.items() if k != '__metadata__']
            maximum = max(v['data_offsets'][1] for v in entries)
            assert maximum + 8 + length == file.stat().st_size
            tensors.append(dict(path=str(file), bytes=file.stat().st_size,
                                tensor_count=len(entries), header_valid=True))
        assert tensors
        models.append(dict(key=spec['key'], source=spec['source'], scope=spec['scope'],
                           revision=spec['revision'], path=str(folder),
                           expected_files_verified=len(spec['files']),
                           source_download_bytes=sum(f['size'] for f in spec['files']),
                           physical_files=True, safetensors=tensors))
    result=dict(status='VERIFIED', utc=utc(), host=socket.gethostname(),
                root=str(destination), models=models, gpu_used=False)
    atomic(root / 'INSTALL_PROOF.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent)
