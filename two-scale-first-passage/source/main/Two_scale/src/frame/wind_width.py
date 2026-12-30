"""Analytic Gaussian wind direction scores of mean zero. Fit jointly in relative scale."""
import numpy as np,json,sys,time
from unified import MEANS
from fc_opt import cache,nom,D,R
from itertools import combinations,product
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def anchor():
 v=np.load(D/'outer_law.npz')
 return v['p'],v['m'],v['v']
def whiten(z,w,hit):
 weights,means,covs=anchor()
 ref=w[:,0]*np.exp(-z[:,0]*MEANS[0]+.5*MEANS[0]**2)
 factor=hit*ref
 Z=z[:,:6]
 sq=np.sum(Z*Z,axis=1)
 O=[];T=[];ZZ=[]
 for i,m in enumerate(means):
  v=covs[i];P=np.linalg.inv(v);x=Z-m;g=x@P
  r=(g*x).sum(1)
  t=g[:,0]/np.sqrt(P[0,0])
  f=.5*(sq-r+t*t-np.linalg.slogdet(v)[1])
  O.append(factor*np.exp(f))
  T.append(t)
  a=x[:,1:]@np.linalg.inv(np.linalg.cholesky(v[1:,1:])).T
  ZZ.append(a)
 return np.stack(O,1),np.stack(T,1),np.stack(ZZ,1)
def cell(O,T,ZZ,width,offset=0.,basis='const'):
 t=(T-offset)/width
 X=O*np.exp(-.5*t*t)/width
 out=[X-1.]
 if 't' in basis.split('+'):out.append(X*t)
 if '2' in basis.split('+'):out.append(X*(t*t-1.)/np.sqrt(2.))
 if 'e' in basis.split('+'):out.extend([X*ZZ[:,:,i] for i in range(5)])
 if 'te' in basis.split('+'):out.extend([X*t*ZZ[:,:,i]for i in range(5)])
 return np.stack(out,2)
def design(z,w,hit,L,wid,basis):
 O,T,ZZ=whiten(z,w,hit)
 return np.column_stack([w*L[:,None]/nom]+[cell(O,T,ZZ,b,offset,basis).reshape(len(w),-1)for b,offset in wid])

def outside(fit,z,w,hit,L):
 wid=fit['widths'];basis=fit['basis']
 kernel=[[wid[h]for h in row] for row in fit['kernel']]
 O,T,Z=whiten(z,w,hit)
 X=[w*L[:,None]/nom]
 for i in range(12):
  args=(O[:,i:i+1],T[:,i:i+1],Z[:,i:i+1,:])
  for h,o in kernel[i%len(kernel)]:
   X.append(cell(*args,h,o,basis)[:,0,:])
 return np.column_stack(X)@np.array(fit['coef'])*nom
