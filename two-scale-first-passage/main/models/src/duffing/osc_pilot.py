"""Locate the oscillator inputs for the standalone quadrature checks."""

from pathlib import Path
import os, sys

base = Path(__file__).resolve().parent
d = base / "examples/Duffing/Duffing"
os.chdir(d)
sys.path.insert(0, str(d))
