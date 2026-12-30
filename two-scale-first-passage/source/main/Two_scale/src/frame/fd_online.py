"""Paired candidate selection and honest, limited-query correction for a nonlinear frame.
Deployment requires the calibration parameters only. No HF oracle labels or reported probabilities."""
from pathlib import Path
from functools import lru_cache
import time,sys,json,numpy as np
from fc_opt import D,R,inclusion,nom
from frame_twin import setup
from design import draw,phaseplan,estimate,allocation
from wind_width import outside
from scipy.special import ndtr
from generate import FineNet,Plane,signals,peaks,save
from sample_joint import candidates
from slicecontrol import slices
M=16384
ns=(2048,4096,8192)
hs=(32,64)
@lru_cache(None)
def bank():
 data=json.loads((R/'full1.json').read_text())
 return {(round(M*x['frac']),x['alloc'],x['cal']):x for x in data}
def decompose(z,w,v,n,b,c):
 model=bank()[n,b,c]['model']
 B=outside(model,z,w,v['hit'],np.zeros(len(z)))
 slopes=np.array(model['coef'][:3])
 return B,slopes
def prob(z,w,v,n,b):
 q=bank()[n,b,4]['prob']
 p=inclusion(z,w,v['peak'],v['obs'].sum(1),v['exp'].sum(1),n,q)
 assert p.min()>0. and p.max()<=1. and abs(p.sum()-n)<2.e-8
 return p
def stages(p,u):
 ix=draw(phaseplan(p,np.arange(len(p))),u)
 assert len(ix)==len(set(ix))==round(p.sum())
 return ix
def union(m,s):
 x=ndtr(m/s)
 return x[:,0]+(1.-x[:,0])*x[:,1]
def projection(w,L,beta):
 return ((w/nom*L[:,None])@beta)*nom
def hplan(z,w,v,f,h,read,spec='common'):
 a=f[:,:,0]
 # Fallback uses the learned complete-storey prediction when the two affine observables
 # cannot represent the controlling response or lie outside the interpolation range.
 state=setup(z,w,a,f,v,h,read,fit='linear')
 pilot=state['j']
 assert len(pilot)<h
 mt,st=state['mt'],state['st']
 c=union(mt,.50*st)
 if spec=='common':p=c
 elif spec=='two':p=.99*union(mt,.45*st)+.01*union(mt,.9*st)
 elif spec=='narrow':p=union(mt,.35*st)
 elif spec=='wide':p=union(mt,.9*st)
 elif spec=='half':p=.5*union(mt,.35*st)+.5*union(mt,.9*st)
 elif spec=='rms':p=union(mt,np.sqrt((.35**2+.9**2)*.5)*st)
 elif spec=='flat':p=np.full_like(c,.5)
 else:raise KeyError(spec)
 risk=state['norm']*np.sqrt(np.maximum(0,p*(1.-p)+(p-c)**2))
 if spec=='flat':risk=np.ones_like(p)
 mask=np.ones(len(z),bool);mask[pilot]=False
 pi=np.ones(len(z));pi[mask]=allocation(risk[mask],h-len(pilot),.02)
 return c,pi,pilot,state['obs'].max(1)>=0.
def limited(z,w,v,f,h,u,read,spec='common'):
 idx=[]
 def safe(i):
  if i in idx or len(idx)>=h:raise RuntimeError('invalid HF call')
  idx.append(i)
  return read(i)
 c,pi,init,Y0=hplan(z,w,v,f,h,safe,spec)
 chosen=stages(pi,u)
 extra=np.setdiff1d(chosen,init)
 data=np.array([safe(int(j))for j in extra])
 Y=np.r_[Y0,data.max(1)>=1.]
 idx=np.array(idx)
 assert len(idx)==len(chosen)==h and set(idx)==set(chosen)
 val=estimate(w,c,pi,idx,Y)
 return val,dict(c=c,pi=pi,init=init,Y=Y,idx=idx)
def subset(v,sel):return {k:v[k][sel]for k in ['peak','sign','time']}
def use(z,w,v,n,h,b,c,u,r,lf,live,mode='common',custom=None):
 assert len(z)==len(w)==M
 p=prob(z,w,v,n,b)
 I=stages(p,u)
 A=1.*(v['peak'].max(1)>=1.)
 if custom is None:B,beta=decompose(z,w,v,n,b,c)
 else:B,beta=custom
 W=w[I]*((n/M)/p[I,None])
 Z=z[I];V=subset(v,I);L,F=lf(I)
 raw,track=limited(Z,W,V,F,h,r,lambda i:live(int(I[i])),mode)
 S=(w.T@A)/M-B.mean(0)
 J=projection(W,L,beta).mean(0)
 raw_control=(W.T@track['c'])/n
 reserve=raw-raw_control
 intermediate=raw_control-W.T@A[I]/n-J
 value=S+intermediate+reserve
 ticket=I[track['idx']]
 return dict(estimate=value,initial=S,selected=intermediate,HFadd=reserve,indices=ticket,
             forced=len(track['init']),rho=p[I],pi=track['pi'][track['idx']],C=track['c'][track['idx']],event=track['Y'],pilot=ticket[:len(track['init'])],cells=I)
