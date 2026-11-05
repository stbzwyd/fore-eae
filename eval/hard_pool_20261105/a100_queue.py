"""Run the existing hard queue over A100's shared files, with no weight transfer."""
from pathlib import Path
import argparse
import hard_queue as queue

ROOT=Path(__file__).resolve().parents[2]
queue.SHARED=ROOT
queue.WORK=ROOT/'validation/hard3_20261105/a100_runtime'
queue.NODE=queue.WORK/'nodes'/queue.HOST

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--supervise',action='store_true');a=parser.parse_args()
    if a.supervise:
        # The shared queue's supervisor invokes its own file. Point only its
        # child entry at this wrapper so runtime bindings survive restarts.
        original=queue.subprocess.Popen
        def spawn(argv,*args,**kwargs):
            argv=list(argv)
            if str(Path(queue.__file__)) in argv:
                argv[argv.index(str(Path(queue.__file__)))]=str(Path(__file__))
            return original(argv,*args,**kwargs)
        queue.subprocess.Popen=spawn
        queue.supervise()
    elif a.run:queue.run()
