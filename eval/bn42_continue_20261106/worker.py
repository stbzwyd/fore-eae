"""Passive E1 diagnostics around the unchanged native worker."""
from pathlib import Path
import sys
E=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(E/'eval'),str(E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50')]
from ranking_diagnostics_20261106 import install
install()
from eae_run import main
if __name__=='__main__':main()
