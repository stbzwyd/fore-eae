"""Use the existing fixed pool lifecycle while preserving active rep1 workers."""
import hashlib,importlib.util,sys
from pathlib import Path
FILE=Path(__file__).resolve();SUPPORT=FILE.parent/'exploration_support_20261027'
FIXED=SUPPORT/'h20_pool_v2.py'
if hashlib.sha256(FIXED.read_bytes()).hexdigest()!='bc48ec152858e4bd91485b2d187ee42f7da2c12365374cdf79101bab7554bcaa':raise ValueError('Fixed pool source changed')
sys.path.insert(0,str(SUPPORT))
spec=importlib.util.spec_from_file_location('h20_pool',FIXED);pool=importlib.util.module_from_spec(spec);sys.modules['h20_pool']=pool;spec.loader.exec_module(pool)
import e0_noise_queue_r2_20261028 as r
q=r.q;q.FILE=FILE;q.base.__file__=str(FILE)
if __name__=='__main__':
 if '--supervise' in sys.argv:raise SystemExit(q.supervise())
 raise SystemExit(q.base.main())
