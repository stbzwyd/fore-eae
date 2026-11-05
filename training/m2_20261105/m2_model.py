"""Public entry for the approved one-prefix64-query M2 pilot."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'small_pilots_20261105'))
from pilot_model import CompressionOnlyConfig, CompressionOnlyPi0
