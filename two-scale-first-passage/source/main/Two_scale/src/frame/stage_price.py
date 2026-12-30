"""Solve the nested first-order budget allocation problem. Independent of physical model."""
import numpy as np
from scipy.optimize import root
def solve_nested(A,B,n,h,g1=.01,g2=.02,fixed=None):
 """min sum A/r+B/e for e<=r, sum r=n,sum e=h; bounds g1*n/M <= r<=1, g2*h/M<=e<=1, or fixed rho=1."""
 a=np.asarray(A,float);b=np.asarray(B,float)
 m=len(a);assert 0<h<n<=m and a.shape==b.shape and (a>=0).all() and (b>=0).all()
 f=np.zeros(m,bool)if fixed is None else np.asarray(fixed,bool)
 l1=g1*n/m;l2=g2*h/m
 assert l2<=l1 and f.sum()+l1*(m-f.sum())<n
 # a zero across almost all entries would produce an undetermined quota. Use negligible strictly positive risks.
 a=np.maximum(a,a.mean()*1.e-21+1.e-270)
 b=np.maximum(b,b.mean()*1.e-21+1.e-270)
 def allocation(x,grad=False):
  u,v=np.exp(x)
  r=(a/u)**.5;e=(b/v)**.5
  mix=(r<e)&~f
  r[mix]=e[mix]=((a[mix]+b[mix])/(u+v))**.5
  r[f]=1.
  r=np.clip(r,l1,1.);e=np.clip(e,l2,1.)
  # a shared block may hit the upper bound, or the common lower r bound may free e
  if mix.any():
   j=mix&(r==l1)
   e[j]=np.clip(np.sqrt(b[j]/v),l2,l1)
  if not grad:return r,e
  ie=(e>l2)&(e<1.);ir=(r>l1)&(r<1.)
  tight=mix&ir
  se=e[tight].sum()
  J=np.array([[r[ir&~tight].sum()+u/(u+v)*se, v/(u+v)*se],
         [u/(u+v)*se,e[ie&~tight&(e!=r)].sum()+v/(u+v)*se]])
  return np.log([r.sum()/n,e.sum()/h]),(-.5*J)/np.array([r.sum(),e.sum()])[:,None]
 x=np.log([(np.sqrt(a[~f]).sum()/(n-f.sum()))**2,(np.sqrt(b).sum()/h)**2])
 z=root(lambda x:allocation(x,True),x,jac=True,options={'factor':.15,'xtol':1.e-10})
 X=z.x
 if np.max(abs(z.fun))>1.e-9:
  X=x.copy()
  for _ in range(90):
   r,e=allocation(X)
   d=np.log([r.sum()/n,e.sum()/h]);X+=d*2.
   if abs(d).max()<1.e-11:break
  z=root(lambda x:allocation(x,True),X,jac=True,options={'factor':.02,'xtol':1.e-10})
  X=z.x
 r,e=allocation(X)
 assert np.max(e-r)<1.e-12 and abs(r.sum()-n)<1.e-7 and abs(e.sum()-h)<1.e-7,(n,h,r.sum(),e.sum(),z.fun)
 return r,e,np.exp(X)
