"""Use the same accepted A100 OpenPI snapshot for FM and CRAFT in this batch."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def run(craft):
    frozen=HERE/'openpi_snapshot'
    for name,digest in json.loads((frozen/'SOURCE_SHA.json').read_text()).items():
        if hashlib.sha256((frozen/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Isolated OpenPI source changed: '+name)
    sys.path.insert(0,str(ROOT/'training'))
    sys.path.insert(0,str(ROOT/'eval'))
    import eae_config
    original=eae_config.prepare_imports
    # Keep the existing client/dependency paths, then make the original import
    # guard recognize this process's frozen policy root on subsequent calls.
    original()
    eae_config.POLICY=frozen
    def prepare():
        original()
        src=str(frozen/'src')
        if src in sys.path:sys.path.remove(src)
        sys.path.insert(0,src)
    eae_config.prepare_imports=prepare
    prepare()
    if craft:
        import craft_serve_20261031
        craft_serve_20261031.install()
    import eae_serve
    eae_serve.main()
