"""NEW controller-only import fix; existing independent workers stay untouched."""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--cohort',choices=('h203','h204'),required=True)
    args,forward=parser.parse_known_args()
    spec=importlib.util.spec_from_file_location('h20_pool',HERE/'exploration_support_20261027/h20_pool_v2.py')
    pool=importlib.util.module_from_spec(spec)
    sys.modules['h20_pool']=pool
    spec.loader.exec_module(pool)
    sys.argv=[str(Path(__file__).resolve())]+forward
    if args.cohort=='h203':
        import explore_cfg_h203_20261027
        return explore_cfg_h203_20261027.base.main()
    import exploration_h20_queue_20261027
    return exploration_h20_queue_20261027.main()

if __name__=='__main__':raise SystemExit(main())
