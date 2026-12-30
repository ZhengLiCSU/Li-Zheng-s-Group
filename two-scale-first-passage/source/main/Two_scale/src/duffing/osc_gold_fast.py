"""Same ODE and output grid, without materializing the full harmonic forcing matrix."""
from osc_gold import *
from osc_fast import solve
def exact_peaks(z,steps=5120):
 y=solve(z,steps,128)
 # Check values close enough to the threshold to matter to an indicator.
 near=np.flatnonzero(np.min(abs(y[:,None]-th),1)<1.e-7)
 if len(near):
  y[near]=physics().solve(z[near],steps)
 assert np.isfinite(y).all() and min(y)>0.
 return y

def groups(i):
 key,j=i
 p=path(key,j)
 if p.exists():return j,-1
 f=loc(key,j)
 if not f.exists():
  seed=[52787013,{'proof_lf':561,'proof2_lf':1713}[key],j]
  st=perf_counter();z,w=sampler(seed,TICK)
  s=perf_counter();lf=exact_peaks(z,256);t=perf_counter();y=exact_peaks(z,640);s2=perf_counter()
  atomic(f,z=z,w=w,lf=lf,fine=y,seconds=np.diff([st,s,t,s2]),seed=seed)
 d=np.load(f)
 t=perf_counter()
 y=exact_peaks(d['z'])
 sec=perf_counter()-t
 v=d['w'][:,None]*(y[:,None]>=th)
 if p.exists():return j,0.
 atomic(p,y=y,seed=d['seed'],full=v.mean(0),sec=sec,s2=np.mean(v**2,0),streaming=1)
 return j,sec
