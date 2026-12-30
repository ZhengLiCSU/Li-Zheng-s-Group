"""Sampling from a normalized count of entries into affine excursions.
The law is exact for the numerical control (not an HF event law). Its discarded
numerically tiny rectangles are omitted both in the draw and in the density.
"""
from marginal import *
from transfer import matrices
from excursions import laplace,projections,smoothcounts
from scipy.special import ndtr,ndtri
from functools import lru_cache
import time
def rectangles(mu,A,threshold=1.):
 # order roof+, drift+, roof-, drift-.
 norm=np.maximum(np.linalg.norm(A,axis=3),1e-14)
 R=np.einsum('nfkl,nfkl->nfk',A[:,:,1:],A[:,:,:-1])/(norm[:,:,1:]*norm[:,:,:-1])
 X=np.concatenate([(threshold-mu)/norm,(threshold+mu)/norm],axis=1)
 t=np.concatenate([R,R],axis=1)
 L=np.zeros_like(X)
 L[:,:,0]=ndtr(-X[:,:,0])
 a=X[:,:,1:];b=X[:,:,:-1]
 sel=(a<9.)&(b>-9.)&(np.abs(t)<1.-1.e-12)
 L[:,:,1:][sel]=laplace(a[sel],b[sel],t[sel])
 L[L<1e-12]=0.
 return norm,t,X,L
def pair_draw(x,y,r,jprob,rand):
 # P(X>x,Y<=y) under a bivariate standard Gaussian.
 # Invert this tail first, then the truncated conditional distribution of Y given X.
 target=np.maximum(rand[:,0]*jprob,np.nextafter(0.,1.))
 lo=x.copy()
 hi=-ndtri(target)
 for _ in range(48):
  mid=(lo+hi)*.5
  ok=laplace(mid,y,r)>target
  lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
 t=(lo+hi)*.5
 e=(y-r*t)/np.sqrt(1.-r*r)
 u=ndtri(np.maximum(rand[:,1]*ndtr(e),np.nextafter(0.,1.)))
 return t,u
def project(z,mu,A,bundle,draw,rand):
 norm,t,X,L=bundle;n=len(z)
 idx=np.flatnonzero(draw&(L.sum((1,2))>1.e-8))
 if not len(idx):return
 C=np.cumsum(L[idx].reshape(len(idx),-1),1)
 pick=(C<=rand[idx,0,None]*C[:,-1:]).sum(1)
 lab,j=np.divmod(pick,L.shape[2]);comp=lab%2
 sign=np.where(lab<2,1.,-1.)
 v=z[idx,6:].copy()
 d1=A[idx,comp,j,:]*(sign/norm[idx,comp,j])[:,None]
 x=X[idx,lab,j]
 x1=-ndtri(np.maximum(ndtr(-x)*rand[idx,1],np.nextafter(0.,1.)))
 ok=j>0
 if ok.any():
  K=idx[ok];b=lab[ok];l=j[ok];f=comp[ok]
  r=t[K,b,l-1]
  d2=A[K,f,l-1,:]*(sign[ok]/norm[K,f,l-1])[:,None]
  d2=(d2-d1[ok]*r[:,None])/np.sqrt(1.-r*r)[:,None]
  x1[ok],x2=pair_draw(x[ok],X[K,b,l-1],r,L[K,b,l],rand[K,1:3])
  v[ok]+=(x2-(d2*v[ok]).sum(1))[:,None]*d2
 v+=(x1-(d1*v).sum(1))[:,None]*d1
 z[idx,6:]=v
 # Verify membership after applying the orthogonal updates.
 assert ((d1*v).sum(1)>x-1.e-9).all()
 if ok.any():
  assert ((A[K,f,l-1,:]*v[ok]).sum(1)*sign[ok]/norm[K,f,l-1]<=X[K,b,l-1]+1.e-9).all()
def exchange(z,draw=None,rand=None,threshold=1.,step=80):
 if draw is None:draw=np.zeros(len(z),bool)
 out={}
 for j in range(0,len(z),step):
  sl=slice(j,j+step)
  u=z[sl];mu,A=matrices(u)
  bundle=rectangles(mu,A,threshold)
  norm,t,X,L=bundle
  if draw[sl].any():project(u,mu,A,bundle,draw[sl],rand[sl])
  U=mu+np.einsum('nfkl,nl->nfk',A,u[:,6:])
  ev=np.concatenate([U>=threshold,U<=-threshold],1)
  ev[:,:,1:]=ev[:,:,1:]&(~ev[:,:,:-1])
  O=(ev&(L>0.)).sum(2);S=L.sum(2)
  m=S.sum(1)
  a=np.where(m>1e-8,O.sum(1)/np.maximum(m,1.e-8),1.)
  if draw[sl].any():
   if not (a[draw[sl]]>0.).all():raise RuntimeError('Draw is not in its assigned event set')
  h=np.argmax(abs(U),axis=2)
  g=np.sign(np.take_along_axis(U,h[:,:,None],axis=2)[:,:,0])
  result=dict(obs=O,exp=S,peak=abs(U).max(2),time=h,sign=g,hit=a)
  for k,val in result.items():out.setdefault(k,[]).append(val)
 return {k:np.concatenate(v)for k,v in out.items()}
def proxy(z,step=96):
 """Evaluate exactly the old hybrid proposal ratio without constructing large maps."""
 from is_reference import standard_logpdf
 samp=get();result=[]
 for i in range(0,len(z),step):
  u=z[i:i+step]
  h,a,b,r=projections(u,samp.map)
  O,S=smoothcounts(h,a,b,samp.tau,samp.shift)
  alpha=np.where(S.sum(1)>1e-220,O.sum(1)/np.maximum(S.sum(1),1.e-220),1.)
  env=outer(u)@samp.prob*np.exp(ANCHOR*(u[:,0]-.5*ANCHOR))
  logphi=standard_logpdf(u)
  old=samp.base.log_components(u)-logphi[:,None]
  raw=np.exp(old)
  p0=raw[:,0]
  q0=raw[:,1:]@samp.prob
  q1=alpha*env
  mix=samp.mass
  q=mix[0]*p0+mix[1]*q0+mix[2]*q1
  result.append(np.c_[q,env,alpha,(mix[1]*q0+mix[2]*q1)/((1.-mix[0])*env),p0,q0])
 return np.vstack(result).T
def inputs(n,rng,theta,policy='joint',eta=.05,level=1.):
 s=get()
 z=sample(n,theta,rng)
 u=rng.random(n)
 raw=u<eta
 # Common random components. The smooth-only and sharp-only comparison laws are separately normalized.
 if policy=='old':raw[:]=True
 if policy=='conditional':
  tags=rng.choice(len(s.prob),n,p=s.prob)
  for i,q in enumerate(s.base.q[1:]):
   ii=tags==i
   if ii.any():z[ii,:6]=q.sample(ii.sum(),rng)[:,:6]
 if policy=='marginal':
  for l in range(0,n,32):s.draw_h(z[l:l+32],rng,True)
 if raw.any():z[raw]=s.sample(raw.sum(),rng)
 r=rng.random((n,3))
 v=exchange(z,(~raw)&(policy in ['joint','conditional']),r,level)
 old,env,alpha,J,p0,tang=proxy(z)
 g=ratio(z,theta);fine=v['hit']
 if policy=='joint':q=g*fine
 elif policy=='conditional':q=env*fine
 elif policy=='marginal':q=g*alpha
 elif policy=='old':q=old
 else:raise KeyError(policy)
 whole=eta*old+(1-eta)*q
 tgt=np.exp(z[:,0:1]*MEANS-.5*MEANS**2)
 w=tgt/whole[:,None]
 v.update(alpha=alpha,mix=J,env=env,old=old,whole=whole,component=raw)
 assert (w>0.).all() and np.isfinite(w).all()
 return z,w,v
