"""Optimize the common-resolution comparison. Physical knot locations can be nonuniform.
Use no measured response on a direction when deciding its grid in this comparison."""
from osc_cells24 import *
D26=X/'D26'
def static26():
 grids0=[]
 for k in [20,24,28,30,32,33,34,36,38,40,42,44,46,48,50,52,54,56,60,65]:
  for band in [(.0,3.,1.),(.7,3.45,.85),(1.8,3.45,.85),(5.,3.45,.85),(3.,3.1,.72),(3.,3.7,.72)]:
   a,b,c=band;d=1.+a*np.exp(-.5*((KNOTS-b)/c)**2)
   # Allocate k nodes across 65 admissible amplitudes using a bounded density.
   r=pay(d[1:-1],k-2)
   idx=np.r_[0,1+np.searchsorted(np.cumsum(r),np.arange(k-2)+.501),64].astype(int)
   assert len(np.unique(idx))==k
   if not any(np.array_equal(idx,l)for l in grids0):grids0.append(idx)
 return grids0
def teach(args):
 seed,j,parts=args
 f=D26/f'static{parts}_{seed}_{j:03d}.npz'
 if f.exists():return
 d=getdata(seed,j)
 weight=density(d['u'])*.0625/angular_ratio(d['z'])[:,None]
 g=static26();table=[]
 for ix in g[j%parts::parts]:
  table.append(learn_cells(np.ascontiguousarray(d['y'][:,ix]),d['u'],d['med'],KNOTS[ix],weight))
 atomic(f,A=np.stack(table))
def train(nw,a,b,parts):
 t=perf_counter()
 with ProcessPoolExecutor(nw)as ex:
  jobs=[(s,j,parts)for j in range(a,b)for s in (380132,6417412,1865981)]
  for i,_ in enumerate(ex.map(teach,jobs)):
   if not i%16:print(i,len(jobs),int(perf_counter()-t),flush=True)
