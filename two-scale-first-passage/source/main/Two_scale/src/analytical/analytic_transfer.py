"""Two normal inputs. The training, pilot, candidate and diagnostic information are separated.
The learned contour is symmetrized in the even coordinate. A six-point pilot
adjusts its location; its crossing probability is integrated independently.
"""
from analytic_design import *
from design import allocation,phaseplan,draw
from assessment import moments
from scipy.integrate import quad
anchor=np.array([-.875,2.125])
A=['original','outer','inner','joint']
def points():
 u=contours(anchor).mean(1)
 return np.c_[np.repeat(anchor,len(BOUNDS)),u.ravel()]
def slopes():
 # Uses the trained network and only the prescribed pilot coordinates.
 z=points();v=z[:,1]
 net=Network()
 def g(y):
  q=np.c_[z[:,0],y]
  return .5*(net(q)+net(q*np.array([1,-1])))
 return (g(v+.01)-g(v-.01))/.02

class Learned:
 def __init__(self,r):
  x=qT.x
  w=np.clip((x-anchor[0])/np.diff(anchor)[0],-.40,1.40)
  self.u=np.maximum(0.,qT.y.mean(axis=1)+(1.-w[:,None])*r[0]+w[:,None]*r[1])
  self.nom=nom
  self.P=self.integrate()
 def predict(self,x):
  return np.array([np.interp(x,qT.x,t)for t in self.u.T]).T
 def integrate(self,m=32):
  x=qT.x
  v,w=np.polynomial.legendre.leggauss(m)
  pts=((x[1:,None]+x[:-1,None])+np.diff(x)[:,None]*v)/2
  a=pts.ravel();p=self.predict(a)
  d=np.exp(-.5*a*a)/np.sqrt(2.*np.pi)*(w*np.diff(x)[:,None]).ravel()
  return d@ndtr(-p)+2.*ndtr(-x[-1])*ndtr(-self.u[[0,-1]]).sum(0)
 def widths(self,x,policy='adaptive'):
  # The interpolation remainder is proportional to the product of the distances to the data sites.
  a=np.abs(x-anchor[0])*np.abs(x-anchor[1])
  std=.00009+.000095*np.minimum(a,48.)
  if policy=='constant':std=np.full(len(x),.00035)
  if policy.startswith('scale'):std=np.full(len(x),float(policy[5:]))
  return std[:,None]*np.ones((1,3))
 def mass(self,x,width=2.0,policy='adaptive'):
  p=self.predict(x)
  v=self.widths(x,policy)
  lo=np.maximum(p-v*width,0.)
  hi=p+v*width
  prob=ndtr(-lo)-ndtr(-hi)
  return lo,hi,prob
 def outer(self,n,rng,tilt,width,rho,policy):
  # Piecewise constant density relative to the standard normal with fine cells and two tail cells.
  if not tilt:return outer(n,rng,'plain')
  xe=np.r_[-np.inf,np.linspace(-6.5,6.5,261),np.inf]
  xm=np.r_[-6.6,(xe[1:-2]+xe[2:-1])/2,6.6]
  W=np.where(xe[:-1]>0,ndtr(-xe[:-1])-ndtr(-xe[1:]),np.diff(ndtr(xe)))
  S=(self.mass(xm,width,policy)[2]/nom).sum(1)
  t=rho+(1.-rho)*S/(W@S)
  u=rng.random(n)
  bins=np.searchsorted(np.cumsum(t*W),u)
  a=xe[bins];b=xe[bins+1]
  r=rng.random(n)
  x=np.where(a>0,-ndtri(ndtr(-b)+W[bins]*r),ndtri(ndtr(a)+W[bins]*r))
  assert np.all((x<=b)&(x>=a))
  return x,t[bins]
 def sample(self,n,seed,law,width=2.0,rho=.20,policy='adaptive'):
  rng=np.random.default_rng([seed,7411])
  x,t=self.outer(n,rng,law in ('outer','joint'),width,rho,policy)
  rg=np.random.default_rng([seed,7412])
  y,v=old(x,rg)
  if law in ('inner','joint'):
   l,h,mass=self.mass(x,width,policy)
   g=np.cumsum(mass/nom,1);p=g[:,-1]
   k=(g<=p[:,None]*rg.random((n,1))).sum(1)
   j=np.arange(n),k
   r=-ndtri(ndtr(-h[j])+mass[j]*rg.random(n))
   F=rg.random(n)>=rho
   y[F]=r[F]*np.where(rg.random(F.sum())<.5,1.,-1.)
   v=1./q0.weight(np.c_[x,y])/qxratio(x)
   yabs=np.abs(y[:,None])
   a=(((yabs>=l)&(yabs<h))/nom).sum(1)/(2.*p)
   assert np.all(a[F]>0.)
   v=rho*v+(1.-rho)*a
  return np.c_[x,y],1./t/v
 def select(self,z,w,h,method='blend',methodU='adaptive',order='shuffle'):
  x=z[:,0];m=np.abs(z[:,1,None])-self.predict(x)
  s=self.widths(x,methodU)
  C=(m>=0).astype(float)
  a=np.minimum(1.,np.maximum(0.,(np.abs(x-.625)-1.5)/2.))
  out=.03+.22*a[:,None]
  if method=='blend':P=(1.-out)*ndtr(m/s)+out*ndtr(m/(s*3.))
  elif method=='rms':P=ndtr(m/(s*np.sqrt(1.+8*out)))
  elif method=='narrow':P=ndtr(m/s)
  elif method=='wide':P=ndtr(m/(3.*s))
  elif method.startswith('std'):P=ndtr(m/float(method[3:]))
  else:raise KeyError
  q=np.linalg.norm(w[:,None]/nom*np.sqrt(np.maximum(P*(1.-P),0.)),axis=1)
  ix=np.arange(len(z))
  if order=='sign':ix=np.lexsort((np.min(abs(m),1),np.argmin(abs(m),1)))
  if order=='x':ix=np.lexsort((x,np.argmin(abs(m),1)))
  pi=allocation(q,h-len(points()),.03)
  plan=phaseplan(pi,ix)
  return P,C,pi,plan
 def estimate(self,z,w,h,u,callback,method='blend',methodU='adaptive',order='shuffle'):
  P,C,pi,plan=self.select(z,w,h,method,methodU,order)
  ids=draw(plan,u)
  Y=callback(z[ids])[:,None]>=BOUNDS
  assert len(ids)==len(np.unique(ids))==h-len(points())
  est=self.P+(w@(P-C)+(w[ids]/pi[ids])@(Y-P[ids]))/len(w)
  return dict(p=est,indices=ids,P=P,C=C,pi=pi,plan=plan)
 def examine(self,z,w,h,u,y,method='blend',methodU='adaptive',order='shuffle'):
  Y=y[:,None]>=BOUNDS
  # In this independent diagnostic the online callback evaluates only the requested inputs.
  a=self.estimate(z,w,h,u,peak,method,methodU,order)
  P,C,pi,plan=[a[k]for k in ['P','C','pi','plan']]
  V=moments(plan,w[:,None]*(Y-P)/len(z),pi)
  assert np.isfinite(a['p']).all()
  return np.stack([a['p'],self.P+(w@(Y-C))/len(z),V,w@Y/len(z)])
