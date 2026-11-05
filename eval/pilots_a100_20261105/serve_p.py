"""P uses its trained raw-prefix model configuration, with normal EAE protocol."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training/small_pilots_20261105'))
from serve import main
if __name__=='__main__':
 sys.argv[1:1]=['--arm','m2']
 main()
