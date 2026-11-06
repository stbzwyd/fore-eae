"""Reuse the accepted expert with single-scene leases for this new campaign only."""
from pathlib import Path
import sys
E=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(E/'training/scaleup_20261104'))
import collect_cf_multihost as original
original.CHUNK_SCENES=1
if __name__=='__main__':raise SystemExit(original.main())
