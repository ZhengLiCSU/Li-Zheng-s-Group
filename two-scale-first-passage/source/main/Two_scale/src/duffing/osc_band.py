"""Low-cost profile pilot for Duffing. The HF solver is not needed for bandwidth fitting."""
from pathlib import Path
import sys,os
import numpy as np
from scipy.special import ndtr
from concurrent.futures import ProcessPoolExecutor
from numba import njit
from scipy.optimize import minimize
import json,time
X=Path(__file__).resolve().parent
DDD=X/'examples/Duffing/Duffing'
th=np.array(json.loads((DDD/'parameters/events.json').read_text())['thresholds'])
nom=np.array([1e-3,1e-4,1e-5])
W=X/'oscillator/bandwidth'
mid=np.array([.006,.009,.012])
width=np.array([.006,.008,.009])
def features(lf):
 a=np.log(lf[:,None]/th)+mid
 t=a/width
 p=.96*ndtr(t)+.04*ndtr(t*.25)
 k=np.abs(t).argmin(1)
 d=t[np.arange(len(t)),k]
 return d,p,k
def inputs(batch):
 x=np.load(X/f'dev/osc{batch}.npz')
 z,w,lf,v=[x[k]for k in ('z','w','lf','fine')]
 d,p,k=features(lf)
 obs=(v[:,None]>=th)*1.-p
 L=w[:,None]/nom
 Y=(L*obs)**2
 return d,w/nom[k],k,Y
@njit(cache=True)
def intensity(u,H,n,floor):
 # Expected squared error under independent selection. Floors and caps exactly enforced.
 if H>=n:return np.ones(len(u))
 p=np.empty_like(u)
 low=floor*H/n
 a=H/(u.sum()+1.e-100)
 for _ in range(50):
  nm=0;nl=0;s=0.
  for j in range(len(u)):
   v=a*u[j]
   if v>=1.:nm+=1
   elif v<=low:nl+=1
   else:s+=u[j]
  b=(H-nm-low*(nl+n-len(u)))/max(s,1.e-100)
  if abs(a-b)<1e-10*max(a,1.e-22):break
  if b<0. or s<=0.:b=.5*a
  a=b
 for j in range(len(u)):p[j]=min(1.,max(low,a*u[j]))
 return p
@njit(cache=True)
def score(d,w,conf):
 r=np.empty_like(d)
 a,b,t,m,tail=conf
 for j in range(len(d)):
  z=d[j]-m;v=(z/a)**2;h=(z/b)**2
  if tail==0.:
   r[j]=w[j]*((1.-t)*np.exp(-.5*v)+t*np.exp(-.5*h))
  else:
   r[j]=w[j]*(1.+v/tail)**(-.5*(tail+1.))
 return r
def calculate(item,conf,n,pad=.025):
 d,w,y,total=item
 q=intensity(score(d,w,conf),n,total,pad)
 return (1./q-1.)@y/total**2
def load(batch):
 d,w,k,y=inputs(batch)
 keep=(np.abs(d)<36.)|(np.max(y,axis=1)>1.e-18)
 u=np.where(keep)[0]
 return d[u],w[u],y[u],len(d)
def train(args):
 n,idx,batches=args
 items=[load(g)for g in batches]
 def val(x,full=False):
  if idx==0:z=[np.exp(x[0]),1.,0.,x[1],0.]
  elif idx==1:z=[np.exp(x[0]),np.exp(x[1]),x[2],x[3],0.]
  elif idx==2:z=[np.exp(x[0]),1.,0.,x[1],np.exp(x[2])]
  z=np.array(z)
  v=np.mean([calculate(c,z,n)for c in items],axis=0)
  return (z,v) if full else np.log(v.mean())
 l,u=np.log(.15),np.log(9.)
 starts=[([.65,0.],[(l,u),(-2,2)])] if idx==0 else [([.22,1.4,.10,-.3],[(l,np.log(3.)),(np.log(2.),u),(.001,.85),(-2,2)]),([.05,1.8,.03,0.],[(l,np.log(3.)),(np.log(2.),u),(.001,.85),(-2,2)])] if idx==1 else [([.34,0.,.6],[(l,u),(-2,2),(-1.,np.log(50.))])]
 opts=[]
 for start,bounds in starts:
  res=minimize(val,start,bounds=bounds,method='L-BFGS-B',options={'ftol':1.e-9,'maxiter':45,'eps':5.e-6})
  opts.append((res.fun,res.x))
 ans=val(min(opts,key=lambda a:a[0])[1],True)
 return np.r_[ans[0],ans[1]]
