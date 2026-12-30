"""Calibrate the sampling distribution in the six physical variables using forward filters only."""
from pathlib import Path
import sys,os
import numpy as np
from scipy.special import logsumexp
from gaussian_controls import fit_gaussian,density_rel
from excursions import get,outer,ANCHOR,MEANS
from events import assemble
D=Path(__file__).resolve().parent
def pilot(n,rng):
 s=get(); iq=rng.choice(len(s.prob),n,p=s.prob)
 z=np.empty((n,38))
 for i,q in enumerate(s.base.q[1:]):
  j=(iq==i)
  if j.any():z[j]=q.sample(j.sum(),rng)
 z[:,6:]=0.
 l=np.concatenate([s.marginal(z[j:j+256]) for j in range(0,n,256)])
 w=np.exp(z[:,:1]*MEANS-.5*MEANS**2-l[:,None])
 stats=assemble(z)
 return dict(z=z[:,:6],w=w,exp=stats['exp'],time=stats['time'])

def em(x,w,k=4,seed=214,iterations=24,reg=.02,factor=1.,group=None):
 x=x[:,:6];n,d=x.shape
 rng=np.random.default_rng(seed)
 w=w/w.sum()
 if group is None:
  centres=x[rng.choice(n,size=k,p=w,replace=False)]
  part=np.eye(k)[np.argmin(np.sum((x[:,None]-centres[None,:])**2,axis=2),axis=1)]
 else:
  part=group
  k=part.shape[1]
 for j in range(iterations+1):
  wk=w[:,None]*part
  prob=wk.sum(0)
  if not (prob>1e-7).all():raise RuntimeError('collapse')
  mean=wk.T@x/prob[:,None]
  cov=np.empty((k,d,d));Y=np.empty((n,k))
  for i in range(k):
   y=x-mean[i]
   C=(y.T*(wk[:,i]/prob[i]))@y
   a,B=np.linalg.eigh(C)
   a=np.clip(a*factor+reg,.04,1.55)
   cov[i]=(B*a)@B.T
   P=(B/a)@B.T
   Y[:,i]=np.log(prob[i])-.5*np.log(a).sum()-.5*((y@P)*y).sum(1)
  part=np.exp(Y-logsumexp(Y,axis=1)[:,None])
 return prob/prob.sum(),mean,cov
def model(x,w,S,fit='emp',k=4,reg=.03,iterations=20,factor=1.,seed=214):
 m=S.sum(1)
 px=np.where(m>.0001,-np.expm1(-m),m)
 r=w/np.maximum((px[:,None]*w).mean(0),1e-16)
 ey=np.linalg.norm(r,axis=1)
 if fit=='emp':eig=ey*px
 elif fit=='raw':eig=ey*m
 elif fit=='sqrt':eig=ey*np.sqrt(px*m)
 else:raise KeyError(fit)
 group=S/np.maximum(m[:,None],1.e-250) if k==4 else None
 return em(x,eig,k,reg=reg,iterations=iterations,factor=factor,group=group,seed=seed)
def ratio(v,theta):
 prob,mean,cov=theta
 R=np.zeros(len(v));x=v[:,:6]
 for i,k in enumerate(prob):
  y=x-mean[i]
  R+=k*np.exp(.5*((x*x).sum(1)-((y@np.linalg.inv(cov[i]))*y).sum(1)-np.linalg.slogdet(cov[i])[1]))
 return R
def sample(n,theta,rng):
 prob,mean,cov=theta
 x=rng.standard_normal((n,38))
 ix=rng.choice(len(prob),n,p=prob)
 for j,m in enumerate(mean):
  a=ix==j
  x[a,:6]=(x[a,:6]@np.linalg.cholesky(cov[j]).T)+m
 return x
