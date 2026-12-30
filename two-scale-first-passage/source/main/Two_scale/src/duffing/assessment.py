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
def quick(z,w,y,a,features,**kwargs):
 m=np.log(a)
 sig=scales(z)
 near=np.abs(m.max(1))<.03
 k=np.full((len(z),1),.001);k[near,0]=scale_nn(z[near],a[near])
 forecasts={f'S{v:g}':prob(m,v*.001)for v in [.6,.8,1.,1.2,1.4,2.,3.]}
 forecasts.update({'knn':prob(m,k),'two':prob(m,sig),'drift':prob(m,[.00165,.0006]),'narrow':prob(m,.000652065),'wide':prob(m,.001913389)})
 forecasts.update({'lead':ndtr(m.max(1)/sig[np.arange(len(z)),m.argmax(1)])})
 return forecasts
def ranking(loader=historical,forecaster=quick,guard=.02,kind='index',ng=range(20)):
 rec=[]
 for g in ng:
  z,w,y,a,f=loader(g)
  x=forecaster(z,w,y,a,f)
  for n in [2048,4096,8192]:
   for j in range(0,8192,n):
    for h in [32,64]:
     sl=slice(j,j+n)
     vals=diagnostics(z[sl],w[sl],y[sl],a[sl],f[sl],h,{k:v[sl] for k,v in x.items()},kind,9231+g,guard)
     rec.append((g,j,n,h,vals))
 return rec
