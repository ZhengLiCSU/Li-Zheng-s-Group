"""Budget-constrained selection over a given importance sample. No access to validation labels."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, stdtr
from scipy.spatial.distance import cdist
D=Path(__file__).resolve().parent
def features(z,a):return np.c_[z[:,0],z[:,3],np.log(a[:,0]/a[:,1])]
@lru_cache(None)
def calibration():
 t=np.load(D/'training_peaks.npz')
 x=features(t['z'],t['a'])
 mu=x.mean(0);sd=x.std(0)
 x=(x-mu)/sd
 err=np.log(t['y'].max(1)/t['a'].max(1))
 ix=np.argsort(cdist(x,x),axis=1)[:,1:]
 def cv(k):
  sq=np.mean(err[ix[:,:k]]**2,1)
  return np.mean(np.log(sq)+err**2/sq)
 k=min([8,12,16,24,32,48,64,96,111],key=cv)
 res=np.log(t['y']/t['a'])
 z=t['z'][:,[0,3]]
 qs=np.array([np.quantile(z[:,0],.75),np.quantile(z[:,1],.95)])
 qs2=z.max(0)
 central=(z<=qs).all(1)
 lo=np.sqrt(np.mean(res[central,1]**2))
 hi=np.sqrt(np.mean(np.r_[res[~central,1],res[:,0]]**2))
 return x,mu,sd,err,k,qs,qs2,lo,hi,(z[:,0].min(),z[:,0].max())
def scale_nn(z,a):
 x,mu,sd,err,k=calibration()[:5]
 ds=cdist((features(z,a)-mu)/sd,x)
 ii=np.argpartition(ds,k-1,axis=1)[:,:k]
 return np.sqrt(np.mean(err[ii]**2,axis=1))
def scales(z):
 q,qmax,lo,hi=calibration()[5:9]
 g=np.clip(((z[:,[0,3]]-q)/(qmax-q)).max(1),0,1)
 return np.c_[np.full(len(z),hi),np.sqrt((1-g)*lo**2+g*hi**2)]
def outside(z,h):
 lim=calibration()[-1]
 gap=np.maximum.reduce([lim[0]-z[:,0],z[:,0]-lim[1],np.abs(z[:,3])-7.,np.abs(z[:,4])-6.])
 out=np.flatnonzero(gap>0)
 if len(out)>=h:out=out[np.argsort(-gap[out],kind='stable')[:h-1]]
 return out
def prob(m,s,nu=0):
 t=m/s
 v=ndtr(t) if not nu else stdtr(nu,t)
 return v[:,0]+(1.-v[:,0])*v[:,1]
def mass(w,a):
 sample=w.T@(a.max(1)>=1)
 return np.linalg.norm(w/np.where(sample>0,sample,1.),axis=1)
def allocation(r,h,guard=.02):
 """Minimize sum R_i / pi_i subject to sum pi=h and g*h/n<=pi<=1. Here r=sqrt(R)."""
 n=len(r)
 if not 0<guard<=1 or not 0<h<=n or not np.all(np.isfinite(r)&(r>=0)):raise ValueError('infeasible')
 if h==n:return np.ones(n)
 if guard==1. or np.max(r)==0:return np.full(n,h/n)
 floor=guard*h/n
 if np.count_nonzero(r)+floor*np.sum(r==0)<=h:
  return np.where(r>0,1.,(h-np.count_nonzero(r))/max(1,(r==0).sum()))
 # Iterative threshold for the simultaneous cap and floor.
 r=r/r.max()
 free=r>0
 t=0.
 for j in range(70):
  sat=(r*t>=1)
  if j==0:low=(r==0)
  else:low=(r*t<=floor)
  free=~(sat|low)
  s=r[free].sum()
  if s==0:break
  u=(h-sat.sum()-floor*low.sum())/s
  if u<=0:break
  v=np.clip(r*u,floor,1.)
  if abs(v.sum()-h)<1.e-10:return v
  t=u
 # Monotone fallback handles widely separated tails
 a=0.;b=1.
 while np.clip(r*b,floor,1).sum()<h:b*=2.
 for _ in range(70):
  c=(a+b)/2
  if np.clip(r*c,floor,1).sum()<h:a=c
  else:b=c
 return np.clip(r*b,floor,1)
def phaseplan(pi,order):
 """Return certainty indices, other indices in selection order, systematic edges."""
 full=np.flatnonzero(pi==1.)
 other=order[pi[order]<1.]
 mid=pi[other]
 h=round(mid.sum())
 edge=np.r_[0.,np.cumsum(mid)]
 assert abs(edge[-1]-h)<2.e-8
 edge[-1]=h
 if len(mid):
  assert np.diff(edge).min()>0 and np.diff(edge).max()<1.+1.e-10
 return full,other,edge
def draw(phase,u):
 full,other,edge=phase
 if not 0<u<1:raise ValueError('open interval required')
 return np.r_[full,other[np.searchsorted(edge,u+np.arange(int(edge[-1])),side='right')-1]]
def order_for(kind,z,a,p,r,rg):
 if kind=='permute':return rg.permutation(len(z))
 if kind=='index':return np.arange(len(z))
 if kind=='conf':return np.argsort(p)
 if kind=='score':return np.argsort(r)
 if kind=='wind':return np.argsort(z[:,0])
 if kind=='mechanism':return np.lexsort((p,a.argmax(1)))
 raise KeyError(kind)
def estimate(w,p,pi,ix,events):
 """Sole observed HF information is the event at each selected index."""
 return (w.T@p+w[ix].T@((events-p[ix])/pi[ix]))/len(p)
