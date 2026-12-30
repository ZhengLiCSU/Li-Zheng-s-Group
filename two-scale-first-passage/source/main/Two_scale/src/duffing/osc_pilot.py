"""Development-only screening study. Solve the two cheap grids on all M for diagnosis."""
from pathlib import Path
import sys,os,time
base=Path(__file__).resolve().parent
d=base/'examples/Duffing/Duffing'
os.chdir(d);sys.path.insert(0,str(d))
from screen import draw,levels,nom,solve,accept
import numpy as np
def pilot(j):
 rng=np.random.default_rng([62471301,151131,j])
 of=base/f'dev/osc{j}.npz'
 if of.exists():return
 m=131072
 t=time.perf_counter()
 z,w=map(np.concatenate,zip(*[draw(8192,rng)for _ in range(16)]))
 a=time.perf_counter()
 lf=solve(z,256)
 b=time.perf_counter()
 v=solve(z,640)
 c=time.perf_counter()
 # the response is available at this grid only for development comparison
 E=v[:,None]>=levels
 mean=(w[:,None]*E).mean(0)
 print(j,'elapsed',np.round(np.diff([t,a,b,c]),3),'ESS',(mean/np.std(w[:,None]*E,0))**2*m,
       'prob',mean,'std pct',np.std(w[:,None]*E,0)/np.sqrt(m)/mean*100,flush=True)
 np.savez(of,z=z,w=w,lf=lf,fine=v)
