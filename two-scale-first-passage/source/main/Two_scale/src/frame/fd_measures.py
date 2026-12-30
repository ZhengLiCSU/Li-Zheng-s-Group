"""Group-wise paired uncertainty. All contrasts keep all 18 conditions."""
from pathlib import Path
import numpy as np,csv,sys,json
D=Path(__file__).resolve().parent;R=D/'crossing_width'
COMB=[(n,h)for n in [2048,4096,8192]for h in [32,64]]
WIND=[50,45,40]

def cell(x):return np.sqrt(np.mean(x,axis=(1,2)))
