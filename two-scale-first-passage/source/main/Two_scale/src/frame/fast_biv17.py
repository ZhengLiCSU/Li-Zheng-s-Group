"""Exact sampling of one Gaussian affine entry (up to numerical precision).
Use a normal lower envelope branch up to the conditional median and the exponential
tangent of the log-concave density beyond that. Keep independent inversion for weak correlation."""
import numpy as np
from scipy.special import log_ndtr,ndtr,ndtri,ndtri_exp
from condlaw import pair_draw,laplace
from time import perf_counter
def trunc(x,y,r,jprob,rng):
 out=np.empty(len(x))
 sd=np.sqrt(1.-r*r)
 c=y/np.maximum(1.e-9,r)
 a=np.maximum(c,x)
 v=np.minimum(0.,(y-r*a)/sd)
 logG=log_ndtr(v)
 k=r/sd*np.exp(-v*v*.5-.9189385332046727-logG)
 rate=a+k
 # The non-tangent fallback follows exactly the inversion previously used in the study.
 use=(r>.2)&(rate>.40)&(np.abs(v)<13.)
 b=np.flatnonzero(~use)
 out2=out.copy()
 if b.size:
  out[b],out2[b]=pair_draw(x[b],y[b],r[b],jprob[b],rng.random((len(b),2)))
 ix=np.flatnonzero(use)
 if len(ix)==0:return out,out2
 lower=np.where(x>=0.,ndtr(-x)-ndtr(-a),ndtr(a)-ndtr(x))
 upper=np.exp(-.5*a*a-.9189385332046727+logG)/np.maximum(rate,.01)
 frac=lower/(lower+upper+1.e-300)
 keep=ix
 for loop in range(180):
  u=rng.random((len(ix),3))
  tail=u[:,0]>=frac[ix]
  if tail.any():
   J=ix[tail]
   # Conditional density of X above the breakpoint is bounded by f(a) exp(-rate*(X-a)).
   z=-np.log1p(-u[tail,1])/rate[J]
   out[J]=a[J]+z
  if (~tail).any():
   J=ix[~tail]
   rand=u[~tail,1]
   p=np.where(x[J]>=0.,ndtr(-a[J])+rand*lower[J],ndtr(x[J])+rand*lower[J])
   out[J]=np.where(x[J]>=0.,-1.,1.)*ndtri(np.clip(p,1.e-300,1.-1.e-16))
  t=(y[ix]-r[ix]*out[ix])/sd[ix]
  z=out[ix]-a[ix]
  accept=log_ndtr(t)-np.where(tail,logG[ix]-k[ix]*z+.5*z*z,0.)
  if accept.max()>1.e-8:raise ArithmeticError('proposal envelope violated')
  ix=ix[np.log(np.maximum(1.e-300,u[:,2]))>accept]
  if not ix.size:break
 if len(ix):raise ArithmeticError('incomplete draws of bivariate event')
 t=(y[keep]-r[keep]*out[keep])/sd[keep]
 out2[keep]=ndtri_exp(log_ndtr(t)+np.log(np.maximum(1.e-300,rng.random(len(keep)))))
 if not np.isfinite(out+out2).all()or not ((out>=x-1.e-9)&(r*out+sd*out2<=y+1.e-9)).all():raise ArithmeticError('event mismatch')
 return out,out2
def check(m):
 rng=np.random.default_rng(175520)
 for a,b,r in [(1.,1.,.995),(4.6,4.62,.999),(.5,.25,.97),(-.3,-.3,.93),(3.,3.9,.999),(-2.,-1.8,.85),(1.,1.,-.5)]:
  x=np.full(m,a);y=np.full(m,b);c=np.full(m,r);f=laplace(x,y,c)
  t=perf_counter();A,B=trunc(x,y,c,f,rng);d=perf_counter()-t
  s=(laplace(A,y,c)/f)
  v=ndtr(B)/ndtr((y-r*A)/(1.-r*r)**.5)
  scores=[(s.mean()-.5)*np.sqrt(m*12),(v.mean()-.5)*np.sqrt(m*12),np.corrcoef(s,v)[0,1]*np.sqrt(m)]
  assert np.max(np.abs(scores))<5.5 and np.isfinite(s+v).all()
  print(a,b,r,'PIT z',np.round(scores,3),'ms',round(d*1000.,2),flush=True)
