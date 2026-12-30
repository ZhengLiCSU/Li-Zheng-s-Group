"""Draw independent first-stage pools and evaluate a blinded HF comparator for each."""
from screen import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys, os
source=Path('samples')
def stamp(n,rep):
 return source/f"n{n}_r{rep:02d}.npz"
def trial(n,rep):
 fn=stamp(n,rep)
 if fn.is_file():
  return str(fn)+' previously computed'
 seed=[2026122467123,n,rep]
 p=pool(n,131072//n,seed)
 t=perf_counter()
 y=solve(p['z'])
 hf_time=perf_counter()-t
 comp=(y[:,None]>=levels)*p['w'][:,None]
 tmp=fn.with_suffix('.tmp.npz')
 np.savez(tmp,**p,y=y,hf_time=hf_time)
 os.replace(tmp,fn)
 return f'{fn} times = {p["times"].sum():.1f}+{hf_time:.1f} hf = {comp.mean(0)/nom}'
