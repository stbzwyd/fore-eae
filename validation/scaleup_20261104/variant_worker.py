"""Use unchanged r4 predicates/worker with a new campaign output namespace."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--phase',choices=['expert','policy'],required=True);p.add_argument('--model',default='expert');p.add_argument('--port',type=int);p.add_argument('--limit',type=int);a=p.parse_args();manifest=json.loads(a.manifest.read_text());source=E/'eval/variant_expand_20261031/craft_worker_r4.py'
 if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest['source_worker_sha256']:raise ValueError('Original variant predicate/worker source changed')
 sys.path.insert(0,str(source.parent));spec=importlib.util.spec_from_file_location('scaleup_variant_reused_worker',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 # r4 uses E only at import-time for imports and here for output; retain its
 # controller, goals and runtime source while relocating the output namespace.
 module.E=a.output_root.resolve()
 argv=[str(source),'--manifest',str(a.manifest),'--phase',a.phase,'--model',a.model]
 if a.port is not None:argv+=['--port',str(a.port)]
 if a.limit is not None:argv+=['--limit',str(a.limit)]
 sys.argv=argv;return module.main()
if __name__=='__main__':main()
