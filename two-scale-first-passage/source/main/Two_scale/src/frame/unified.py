"""Signed response and environmental density calibration. Unbiased if the auxiliary fit is independent of the evaluation inputs."""
from pathlib import Path
import numpy as np,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'assets/code'))
from is_reference import MEANS
def broad_scale():
 p=np.load(D/'dev/env_16384.npz')
 mass=p['exp'].sum(1)
 return np.mean(p['w']*(-np.expm1(-mass))[:,None],0)
def basis(z,w,v,name='event'):
 """Normalized global and local auxiliary measures, all with exact mean zero."""
 q=v['whole'];G=v['gs'];S=v['exp'];M=S.sum(1);O=v['obs'];m=O.sum(1)
 T=G*(v['hit']/q)[:,None]-1.
 A=G*(v['mix']/q)[:,None]-1.
 r=O-S*v['mix'][:,None]
 # conversion of conditional cancellation to each target wind density
 if name=='event':return T
 if name=='smooth':return A
 if name=='merged':return np.c_[A,T]
 scale=broad_scale()
 B=(r[:,:2]+r[:,2:])/(1+.35*M[:,None])
 parts=[B*w[:,i:i+1]/scale[i] for i in range(3)]
 if name=='res':return np.column_stack(parts)
 if name=='coupled':return np.column_stack([T,A]+parts)
 if name=='balanced':return np.column_stack([A]+parts)
 if name=='fine':return np.column_stack([T]+parts)
 raise ValueError(name)
def cross(z,w,p,v,name='event',reg=.04,K=4):
 # equal, predetermined folds. Selection labels are excluded from the fit.
 X=basis(z,w,v,name)
 Y=w*p[:,None]
 y=np.ones(len(z),bool)
 out=np.zeros_like(w)
 for ix in np.array_split(np.arange(len(z)),K):
  y[:]=True;y[ix]=False
  A=X[y];B=Y[y]-Y[y].mean(0)
  coeff=np.linalg.solve(A.T@A+reg*len(A)*np.eye(X.shape[1]),A.T@B)
  out[ix]=X[ix]@coeff
 return out
