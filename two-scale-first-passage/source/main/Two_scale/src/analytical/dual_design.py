"""Matched conditional sampling. Scores are fitted on a common calibration set.
Every scheme uses the same physical observations for each shared query.
"""
from dual_online import *
from pathlib import Path
import json
import os
from functools import lru_cache
WORK=TGT/'profiles'
def callback(p):
 return np.concatenate([peak(p[j:j+128])for j in range(0,len(p),128)])
def train(m=768):
 # Once per unique position. No simulated phases cause any new HF calls.
 g=Section(57)
 dst=WORK/f'training_{m}.npz'
 if not dst.exists():
  u=(np.arange(m)+.5)/m
  x,w=g.transform(u)
  Q=np.stack([np.c_[x,g.evaluate(x,k)[0]]for k in range(3)])
  assert np.unique(Q.reshape(-1,2),axis=0).shape[0]==m*3
  O=callback(Q.reshape(-1,2)).reshape(3,m)
  np.savez(dst,z=Q,y=O)
 d=np.load(dst)
 for k in range(3):
  f=d['z'][k];assert len(f)==m
  x=f[:,0]
  assert np.array_equal(f[:,1],g.evaluate(x,k)[0])
 return d
def calibration(g,phasebase=8781,m=768,phase=.5,R=384):
 d=train(m)
 x,w=g.transform((np.arange(m)+phase)/m)
 params=[];details=[]
 for h in (32,64):
  par=[];stats=[]
  for k in range(3):
   a,s,b=g.evaluate(x,k)
   assert np.array_equal(d['z'][k],np.c_[x,a])
   v=np.maximum(0.,a+np.clip((BOUNDS[k]-d['y'][k])/b,-np.maximum(.05,s*10.),np.maximum(.05,s*10.)))
   Z=w[:,None]*(half(matrix(x,k))-half(a)).T;Y=w*diff(v,a)
   q=quotas(h)[k]-1
   u=rr(phasebase,m,h,k,3).random((R,1))
   tx=(u+np.arange(q))/q*m-phase
   ii=np.floor(tx).astype(int);a=tx-ii
   idx=ii%m;ip=(ii+1)%m
   pred0=np.mean((1.-a)*Y[idx]+a*Y[ip],1)
   F=(Z[idx]*(1.-a)[:,:,None]+Z[ip]*a[:,:,None]).mean(1)
   out=orthogonal(F,pred0)
   if out['mse'][2]>=out['mse'][1]:
    out['two']=out['single'].copy();out['mse'][2]=out['mse'][1]
   par.append([out['single'],out['two']])
   stats.append(out['mse'])
  params.append(par);details.append(stats)
 return np.array(params),np.array(details)

def priority(v,w,x,t,s,u,k,mode):
 if mode=='uniform':return np.full_like(v,1./v.shape[1])
 rho=cover(x,k)
 if mode=='risk':
  r=np.where(rho==1.,1.,2*phi(v)*t)
 elif mode=='slope':
  r=np.where(rho==1.,1.,2*phi(v)*np.sqrt(t*(t+.002*np.abs(u))))
 elif mode=='mixed':
  r=np.where(rho==1.,1.,2*phi(v)*(.0005*s+.002*np.abs(u)))
 else:raise ValueError(mode)
 p=w*r
 return .2/p.shape[1]+.8*p/p.sum(1,keepdims=True)
