"""Unseen 45-storey nonlinear plane-frame paths. Full HF labels for evaluation ONLY."""
from pathlib import Path
import os,sys,time,hashlib
D=Path(__file__).resolve().parent
for k in ['OMP_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['NUMBA_CACHE_DIR']=str(D/'cacheHF')
sys.path.insert(0,str(D/'assets'/'code'))
from run import Plane,peaks,save
from fine import FineNet
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
def init(kind):
 global f,net,out
 f=Plane()
 net=FineNet(100) if kind!='reference' else None
 out=D/'archive'/kind
 out.mkdir(parents=True,exist_ok=True)
def signals(l,u):
 out=[]
 for k in (0,1):
  if k==0:
   a=np.diff(u,axis=0,prepend=0.)/.0072;b=np.diff(l,axis=0,prepend=0.)/.0072
  else:a=u[-1:]/.1;b=l[-1:]/.1
  i,j=np.unravel_index(np.abs(a).argmax(),a.shape)
  sg=np.sign(a[i,j]);r=a[i]*sg;d=r-b[i]*sg
  out.append([r[j],i,j,sg,d[j],np.abs(d).max(),np.std(d),np.max(abs(b)),r[j]-r[max(0,j-2)],r[j]-r[max(j-1,0)],np.std(r)])
 return np.array(out)
def block(job):
 g,l=job
 dest=out/f'pack{g}_{l:04}.npz'
 if dest.exists():return 0
 z=np.load(out/f'in{g}.npz')['z'][l:l+64]
 ts=time.time()
 y=np.array([peaks(f.simulate(u)) for u in z])
 assert y.shape==(64,2) and np.isfinite(y).all()
 add={}
 if net is not None:
  s=np.array([signals(*net.both(u)) for u in z])
  assert s.shape==(64,2,11) and np.isfinite(s).all()
  add={'pred':s[:,:,0],'features':s}
 save(dest,y=y,idx=np.arange(l,l+64),**add)
 return time.time()-ts
