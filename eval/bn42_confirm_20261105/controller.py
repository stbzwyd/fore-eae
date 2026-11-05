"""Exactly one clean bn42 E0 and E1; existing datasets, no automatic rep1."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval/hard_pool_20261105'))
import hard_queue as queue

queue.SHARED=ROOT
queue.WORK=ROOT/'validation/bn42_confirm_20261105/runtime'
queue.NODE=queue.WORK/'nodes'/queue.HOST

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--supervise',action='store_true');a=parser.parse_args()
    if a.supervise:
        original=queue.subprocess.Popen
        def spawn(argv,*args,**kwargs):
            argv=list(argv)
            if str(Path(queue.__file__)) in argv:argv[argv.index(str(Path(queue.__file__)))]=str(Path(__file__))
            return original(argv,*args,**kwargs)
        queue.subprocess.Popen=spawn
        queue.supervise()
    elif a.run:queue.run()
