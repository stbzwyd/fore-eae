"""CPU-only import of the reused H20 simulation environment."""
import datetime
import json
import os
from pathlib import Path
import socket
import traceback

root=Path(os.environ['FORE_POOL_SHARED_ROOT'])
host={'dsw-256308-895bf55d5-cv7pl':'h20-1','dsw-256309-594799c9bb-hrf9t':'h20-2'}[socket.gethostname()]
row=dict(status='STARTED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=host,
         physical_root=str(root),cwd=os.getcwd(),visible_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_test=False)
try:
    import numpy,torch,sapien
    row.update(status='PASS',numpy=numpy.__version__,torch=torch.__version__,cuda_build=torch.version.cuda,
               sapien_file=sapien.__file__)
except Exception:
    row.update(status='FAIL',error=traceback.format_exc())
path=root/'validation/gpu_pool_20261104/nodes'/host/'IMPORT_READY.json'
path.parent.mkdir(parents=True,exist_ok=True)
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
print(json.dumps(row,indent=2))
raise SystemExit(0 if row['status']=='PASS' else 1)
