"""Auxiliary Gaussian excursion measures on the existing wind harmonic transfer map.
Inputs and likelihoods only. Every column has known expectation zero or one.
"""
from pathlib import Path
import os,sys,time
D=Path(__file__).resolve().parent
os.environ['NUMBA_CACHE_DIR']=str(D/'cacheHF')
sys.path.insert(0,str(D/'assets/code'))
from proposal import sampler,ANCHOR,IDX
from is_reference import MEANS
import numpy as np
from math import sqrt,exp,sin,cos,tanh,pi
from scipy.special import ndtr,owens_t
from numba import njit
from functools import lru_cache
@lru_cache(None)
def get():return sampler()
@njit(cache=True,fastmath=True)
def projections(z,M):
 n=len(z);L=M.shape[2]
 h=np.empty((n,L));a=np.empty((n,L));b=np.empty((n,L));r=np.empty((n,L))
 prev=np.zeros(32)
 for k in range(n):
  g=min(148.,max(0.,(z[k,0]-.6)/.05));i=min(147,int(g));u=g-i
  s=min(4.,max(-4.,z[k,3]));d=min(4.,max(-4.,z[k,4]))
  T=min(.45/.18,max(.05/.18,exp(.1*z[k,1])))
  V=min(.45/.15,max(.03/.15,exp(.15*z[k,2])))
  p=2*pi*(.5+.16*tanh(z[k,5]))
  v=np.array([T*cos(p),T*sin(p),V*cos(p),V*sin(p)])
  norm=1.
  for j in range(L):
   ss=0.;value=0.;det=0.;cr=0.
   for l in range(36):
    x=(1-u)*(M[i,0,j,l]+s*M[i,1,j,l]+s*s*M[i,2,j,l]+d*M[i,3,j,l]+d*d*M[i,4,j,l])+u*(M[i+1,0,j,l]+s*M[i+1,1,j,l]+s*s*M[i+1,2,j,l]+d*M[i+1,3,j,l]+d*d*M[i+1,4,j,l])
    if l<32:
     ss+=x*x
     value+=x*z[k,l+6]
     cr+=x*prev[l]
     prev[l]=x
    else:det+=v[l-32]*x
   last=norm
   norm=max(1.e-12,sqrt(ss))
   h[k,j]=value/norm;a[k,j]=(1.-det)/(norm*T);b[k,j]=(1.+det)/(norm*T)
   r[k,j]=min(1.,max(-1.,cr/(last*norm))) if j%86 else 0.
 return h,a,b,r

def laplace(x,y,r):
 """P(X>x,Y<=y) for two standardized Gaussians correlated by r."""
 a=np.maximum(np.abs(x),1.e-90);b=np.maximum(np.abs(y),1.e-90)
 q=np.where((x<0)==(y<0),r,-r)
 s=np.sqrt(np.maximum(1.-q*q,1e-30))
 sx=ndtr(-a);sy=ndtr(-b)
 joint=.5*(sx+sy)-owens_t(a,(b/a-q)/s)-owens_t(b,(a/b-q)/s)
 joint=np.maximum(0,np.minimum(joint,np.minimum(sx,sy)))
 return np.where(x>=0,np.where(y>=0,sx-joint,joint),np.where(y>=0,1.-sx-sy+joint,sy-joint))
def onset(h,a,b,r,offset=0.,factor=1.):
 """Count excursion onsets and obtain the exact conditional mean over the 32 harmonics."""
 h=h.reshape(len(h),4,-1)
 r=r.reshape(h.shape)
 obs=mean=0.
 for v,j in [(a,h),(b,-h)]:
  x=(v-offset).reshape(h.shape)
  m=j>x
  obs=obs+m[:,:,0].astype(float)+(m[:,:,1:]&(~m[:,:,:-1])).sum(2)
  mean=mean+ndtr(-x[:,:,0])+laplace(x[:,:,1:],x[:,:,:-1],r[:,:,1:]).sum(2)
 return obs,mean
def smoothcounts(h,a,b,tau,offset):
 A=(a-offset);B=(b-offset)
 scale=np.sqrt(1.+tau*tau)
 f=get().factor
 obs=(ndtr((h-A)/tau)+ndtr((-h-B)/tau))*f
 mass=(ndtr(-A/scale)+ndtr(-B/scale))*f
 return obs.reshape(len(h),4,-1).sum(2),mass.reshape(len(h),4,-1).sum(2)
def outer(z):
 """Ratios of all 18 normalized marginal measures to the anchor normal N(3.7,1) x phi_5."""
 s=get();b=s.bank;idx=b.index(z)
 N=b.N[idx,:,:4]
 v2=np.maximum(0.,1.-(N*N).sum(2))
 loc=np.einsum('ij,ikj->ik',z[:,1:5],N)-b.B[idx]
 laws=[]
 for law in s.base.q[1:]:
  h=ndtr((loc+law.shift)/np.sqrt(law.tau**2+v2))
  t=(h*law.factor[idx]).sum(1)/law.tot[idx]
  laws.append(t*law.cell[idx]/b.base[idx])
 marg=np.array(laws).T
 return marg
@lru_cache(None)
def integrated():
 s=get();b=s.bank
 cells=np.array([i.cell for i in s.base.q[1:]])
 t=cells.T@s.prob
 laws=[]
 import json
 spec=json.loads((D/'assets/envelope/design.json').read_text())
 for law,par in zip(s.base.q[1:],spec['parameters']):
  per=b.p*law.tot**par[-1]
  np.testing.assert_allclose(law.cell,(per/per.sum(1,keepdims=True)).mean(0),rtol=1e-12)
  laws.extend(per/per.sum(1,keepdims=True))
 return t,np.array(laws).T
def compute(z,w):
 s=get(); idx=s.bank.index(z)
 # anchor * phi / q, via the likelihood ratio for the first wind.
 base=w[:,0]*np.exp((ANCHOR-MEANS[0])*(z[:,0]-.5*(ANCHOR+MEANS[0])))
 h,a,b,r=projections(z,s.map)
 marg=outer(z)
 mix=marg@s.prob
 Q=base*mix
 t,weights=integrated()
 rc=weights[idx]/t[idx,None]
 # alternative conditional densities of harmonic coefficients. Conditional mean must be exactly unity.
 Y,M=smoothcounts(h,a,b,s.tau,s.shift)
 ok=M.sum(1)>1.e-220
 harm=np.where(ok,Y.sum(1)/np.maximum(M.sum(1),1e-220),1.)
 G=Q*harm
 P=base[:,None]*marg*harm[:,None]
 assert (G<1.39000001).all()
 O,S=onset(h,a,b,r)
 def replace(O,S,rel):
  d=O[:,0]+rel*O[:,1:].sum(1)
  mean=S[:,0]+rel*S[:,1:].sum(1)
  return np.where(mean>1.e-14,d/np.maximum(mean,1.e-14),harm)
 T=Q*replace(O,S,1.)
 V=Q*replace(O,S,.5)
 U=Q*replace(O,S,2.)
 J,K=smoothcounts(h,a,b,.03,.005)
 K1=Q*replace(J,K,1.)
 J,K=smoothcounts(h,a,b,.008,.0)
 K2=Q*replace(J,K,1.)
 eps=.04
 J,K=onset(h,a,b,r,eps)
 Z=Q*replace(J,K,1.)
 J,K=onset(h,a,b,r,-eps)
 Z2=Q*replace(J,K,1.)
 return dict(outer=rc,normal=Q,per=P,tilt=G,cross=T,driftlo=V,drifthi=U,smooth=K1,sharp=K2,shallow=Z,deep=Z2,measure=O,cond=S,alpha=harm)
def batch(z,w,step=128):
 out={}
 for j in range(0,len(z),step):
  add=compute(z[j:j+step],w[j:j+step])
  for key,v in add.items():out.setdefault(key,[]).append(v)
 return {k:np.concatenate(v) for k,v in out.items()}
