"""Use isolated Python dependencies and the pinned upstream implementation."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b343_global_gemma4_e4b'
VENDOR=ROOT/'vendor/G2_Reader'
sys.path.insert(0,str(ROOT/'experiments/b333_g2_reader/runtime'))
sys.path.insert(0,str(VENDOR))
