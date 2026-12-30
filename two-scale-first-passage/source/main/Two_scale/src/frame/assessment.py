"""Offline assessment only, requires all HF labels after the law has been chosen."""
import numpy as np
from design import *
def moments(phase,e,pi,detail=False):
 """Exact mean/variance over one independent uniform phase, conditional on the ordering."""
 full,j,edge=phase
 h=int(edge[-1])
 if not h:return np.zeros(e.shape[1])
 q=e[j]/pi[j,None]
 first=np.searchsorted(edge,np.arange(h),side='right')-1
 delta=np.diff(q,axis=0)
 turns=edge[1:-1]%1
 active=np.flatnonzero((turns>0)&np.any(delta!=0,axis=1))
 rank=active[np.argsort(turns[active])]
 lengths=np.diff(np.r_[0.,turns[rank],1.])
 vals=np.cumsum(np.vstack([q[first].sum(0)-e[j].sum(0),delta[rank]]),axis=0)
 variance=lengths@(vals**2)
 if detail:return variance,lengths,vals
 return variance
def historical(g):
 data=np.load(D/f'dev/old{g}.npz')
 return [data[k] for k in ('z','w','y','pred')]+[np.load(D/f'dev/extra{g}.npz')['features']]

def diagnostics(z,w,y,a,features,h,forecasts,kind='index',seed=8291,guard=.02):
 full=(y.max(1)>=1);total=w.T@full
 pr=mass(w,a)
 out=outside(z,h)
 mask=np.ones(len(z),bool)
 mask[out]=False
 results={}
 for name,v in forecasts.items():
  if isinstance(v,tuple):p,r=v
  else:
   p=v
   r=pr*np.sqrt(v*(1.-v))
  pi=np.ones(len(z))
  pi[mask]=allocation(r[mask],h-len(out),guard)
  e=(full-p)[:,None]*w/total
  ind=((e**2).T@(1./pi-1.))
  if kind is None:sq=ind
  else:
   phase=phaseplan(pi,order_for(kind,z,a,p,r,np.random.default_rng(seed)))
   sq=moments(phase,e,pi)
  results[name]=[sq,ind,(pi==1.).sum()]
 return results

def summary(rec):
 for k in rec[0][-1]:
  s=np.array([np.mean([v[k][0] for g,j,n,h,v in rec if (n,h)==(N,H)],0) for N in [2048,4096,8192] for H in [32,64]])
  a=np.mean(s)**.5*100
  print(k,round(a,5),np.round(s.mean(1)**.5*100,4),np.round(s.mean(0)**.5*100,4))
