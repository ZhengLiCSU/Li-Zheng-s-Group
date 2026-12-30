"""Paired Gaussian scale calibration in a conditional velocity coordinate.
Regression targets are cheap initial probabilities, no validation result is used in fitting."""
from wind_width import whiten
from joint_frame import *
from f2_project import dev
from fd_data import readsource
from scipy.linalg import solve
from scipy.optimize import minimize
from pathlib import Path
from hashlib import sha256
A=D/'W7'/'spectrum';A.mkdir(exist_ok=True,parents=True)
def setx(z,w,v,L,k,setting,training):
 X,T,B=whiten(z,w,v['hit']);t,w=w/nom,w
 # wD has mean zero under each target. Other columns are normalized Gaussian density controls.
 Y=union(*resolution(z,v))[:,None]*t
 # include the precomputed conditional term as a common control
 J=t*L[:,None]
 if setting==0:W=np.ones((len(z),12,1))
 if setting==1:W=np.concatenate([np.ones((len(z),12,1)),B],2)
 if setting==2:
  W=np.concatenate([np.ones((len(z),12,1)),B,(B**2-1.)/2.**.5],2)
 if setting==3:
  W=np.concatenate([np.ones((len(z),12,1)),B,(B**2-1.)/2.**.5,(B[:,:,:,None]*B[:,:,None,:])[:,:,*np.triu_indices(5,1)]],2)
 return X,T,W,J,Y
def subset(te,g):
 return tuple(x[g]for x in te)
def training(rows,setting):
 z,w,v,L,q=dev()
 rng=np.random.default_rng(953277)
 k0=rng.choice(len(z),rows,replace=False)
 k1={k:t[k0]for k,t in v.items()}
 return setx(z[k0],w[k0],k1,L[k0],0,setting,True),q[k0]
def expanded(p,family):
 # same-width double-centre and free two-width families have two kernels per environmental component
 if family==0:return p.reshape(12,1,2)
 if family==1:
  a=p.reshape(12,3)
  return np.stack([np.stack([a[:,0],a[:,1]],1),np.stack([a[:,0],a[:,2]],1)],1)
 if family==2:return p.reshape(12,2,2)
 if family==3:
  a=p.reshape(12,3)
  return np.stack([np.stack([a[:,0],a[:,2]],1),np.stack([a[:,1],a[:,2]],1)],1)
 if family==4:return p.reshape(12,1,2)
 raise KeyError(family)
def contract(g,f):
 if f==1:return np.c_[g[:,:,0].sum(1),g[:,:,1]].ravel()
 if f==3:return np.c_[g[:,:,0],g[:,:,1].sum(1)].ravel()
 return g.ravel()
def design(P,data,fam):
 X,T,W,J,Y=data
 arg=expanded(P,fam)
 w=np.exp(arg[None,:,:,0]);q=(T[:,:,None]-arg[None,:,:,1])/w
 density=(X[:,:,None]/w)*np.exp(-.5*q*q)
 raw=density[:,:,:,None]*W[:,:,None,:]
 raw[:,:,:,0]-=1.
 if fam==4:
  # first derivative permitted as an equally large single-scale basis
  V=(density*q)[:,:,:,None]*W[:,:,None,:]
  raw=np.concatenate([raw,V],2)
 return np.c_[J,raw.reshape(len(X),-1)],(q,w,density)
def train(data,Q,fam,ridge,initial,limit=45):
 X,T,W,J,Y=data
 q=Q/Q.sum();Yc=Y-q@Y;Val=(Yc*q[:,None])
 # small diagonal stabilization handles coincident centres
 reg=ridge*np.ones(3+W.shape[2]*(12 if fam==0 else 24))
 def loss(P,final=False):
  B,(d,a,D)=design(P,data,fam)
  Z=B-q@B
  R=Z.T@(q[:,None]*Z)+np.diag(reg)
  c=Z.T@Val
  b=solve(R,c,assume_a='pos')
  U=Z@b-Yc
  cost=np.sum(q@(U*U))+(reg@(b*b)).sum()
  if final:return b,cost
  grad=U*(2.*q[:,None])
  G=b[3:].reshape(12,-1,W.shape[2],3)
  t0=np.einsum('iv,ijk,jlkv->ijl',grad,W,G,optimize=True)
  u=np.stack([d*d-1.,d/a],3)
  if fam==4:
   v=u*(t0[:,:,:1]+d*t0[:,:,1:])[:,:,:,None]
   v[:,:,:,0]-=t0[:,:,1:]*d
   v[:,:,:,1]-=t0[:,:,1:]/a
  else:v=u*t0[:,:,:,None]
  delta=np.sum(v*D[:,:,:,None],0)
  return cost,contract(delta,fam)
 limits=[(np.log(.15),np.log(1.3)),(-1.15,1.15)]
 bounds0={0:limits,1:limits+[limits[1]],2:limits*2,3:[limits[0]]+limits,4:limits}
 bounds=12*bounds0[fam]
 if limit==0:
  u=initial
  d,g=loss(u)
  for j in [0,1,2,4,len(u)-3]:
   e=u.copy();e[j]+=1.e-6;r=loss(e)[0];e[j]-=2.e-6;l=loss(e)[0]
   np.testing.assert_allclose((r-l)*5.e5,g[j],atol=1.e-7)
  return
 r=minimize(loss,initial,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=limit,ftol=5.e-9))
 b,cost=loss(r.x,True)
 return dict(fam=fam,P=r.x.tolist(),b=b.tolist(),risk=float(cost),steps=int(r.nit),converged=bool(r.success))
def value(model,data):
 B,_=design(np.asarray(model['P']),data,model['fam'])
 return B@np.asarray(model['b'])
