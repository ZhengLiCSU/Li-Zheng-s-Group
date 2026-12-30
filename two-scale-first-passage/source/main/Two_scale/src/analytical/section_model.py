"""Analytical calibration. No event probability or validation HF output enters sampling."""
from analytic_transfer import *
from scipy.special import ndtr,ndtri,gammaln
from functools import lru_cache
from scipy.spatial import cKDTree
PTH=R/'resolution'
TGT=PTH/'sections'
M=np.load(PTH/'nncontour.npz')
X=M['x'];BASE=M['new'].copy()
BAD=(abs(M['err'])>.0001)
BASE[BAD]=M['top'][BAD]
DX=X[1]-X[0]
def interp(u,x,k):
 a=((x-X[0])/DX).clip(0,len(X)-1)
 i=np.minimum(np.asarray(a,dtype=int),len(X)-2);r=a-i
 return u[i,k]+r*(u[i+1,k]-u[i,k])
def phi(x):return np.exp(-.5*x*x)/np.sqrt(2*np.pi)
def half(x):return 2*ndtr(-x)
def diff(a,b):
 # integral of H(|Z|>=a) - H(|Z|>=b)
 return 2*(ndtr(-a)-ndtr(-b))
def auxintegral(c,n=12):
 v,w=np.polynomial.legendre.leggauss(n)
 pts=(X[1:,None]+X[:-1,None]+v*DX)*.5
 t=pts.ravel()
 pw=phi(t)*(w*np.full_like(pts,DX*.5)).ravel()
 e=np.array([pw@half(interp(c,t,j))for j in range(3)])
 return e+ndtr(-7)*half(c[[0,-1]]).sum(0)
class Section:
 def __init__(self,index='base',env='shared'):
  m=np.load(PTH/'backfit_s.npz')
  d=np.load(PTH/'rootbase.npz')
  n=len(d['z'])
  pred=0.*m['pred'][57] if index=='base' else m['pred'][int(index)]
  self.c=np.maximum(0.,BASE+np.clip(pred[n:].reshape(-1,3),-.04,.04))
  self.a=auxintegral(self.c)
  self.b=np.clip(M['slope'],.25,10.)
  r=d['z']-pred[:n]
  x=d['q']*[1.,1.7]
  dist,ii=cKDTree(d['v']*[1.,1.7]).query(x,k=24)
  w=1./(.08+dist**2)**1.25
  s=np.sqrt((w*r[ii]**2).sum(1)/w.sum(1)).reshape(-1,3)
  a=dist[:,5].reshape(-1,3)
  ep=abs(X[:,None])
  s=s*(1+np.maximum(0.,a-.43)**2)
  if index=='base':
   self.scale=s.clip(.00015,.06)
  else:
   self.scale=(s+1.5e-6+(np.maximum(ep-3.,0.)**4)*2.e-5).clip(.000002,.035)
  mid=(X[1:]+X[:-1])/2.
  edges=np.r_[-np.inf,X,np.inf]
  mass=np.where(edges[:-1]>0,ndtr(-edges[:-1])-ndtr(-edges[1:]),np.diff(ndtr(edges)))
  W=self.scale*phi(self.c)*2.
  score=np.vstack([W[0],(W[1:]+W[:-1])/2,W[-1]])
  score/=mass@score
  # Add defensive coverage of the input tails near alternative crossing modes.
  tail=(abs(np.r_[-7.25,mid,7.25])>5.8).astype(float)
  tail=tail/(mass@tail)
  if env=='shared':
   sh=np.mean(score,1)
   score[:]=sh[:,None]
  edge=(abs(np.r_[-7.25,mid,7.25])>.95*np.min(BOUNDS)).astype(float)
  edge=edge/(mass@edge)
  self.sampling=.97*score+.02+.005*tail[:,None]+.005*edge[:,None]
  self.cdf=np.vstack([np.zeros(3),np.cumsum(self.sampling*mass[:,None],0)])
  self.cdf[-1]=1.
  self.edges=edges
  self.mass=mass
 def transform(self,u,k=0):
  ix=np.searchsorted(self.cdf[:,k],u,'right')-1
  p=self.sampling[ix,k]
  a=self.edges[ix]
  lo=(u-self.cdf[ix,k])/p
  x=np.where(a>=0,-ndtri(np.maximum(ndtr(-a)-lo,1.e-20)),ndtri(ndtr(a)+lo))
  return x,1/p
 def evaluate(self,x,k):return tuple(interp(f,x,k)for f in (self.c,self.scale,self.b))
def density(t,nu):
 if nu==0:return phi(t)
 return np.exp(gammaln(.5*(nu+1.))-gammaln(.5*nu))/np.sqrt(np.pi*nu)*(1.+t*t/nu)**(-.5*(nu+1.))
def cover(x,k):
 return np.where(abs(x)>.95*BOUNDS[k],1.,.02)
def conditional(y,a,s,nu,rho=.02):
 return rho*2*phi(y)+(1.-rho)*(density((y-a)/s,nu)+density((y+a)/s,nu))/s
def sample(a,s,rg,nu=3,rho=.02):
 y=abs(a+s*(rg.standard_normal(a.shape) if nu==0 else rg.standard_t(nu,size=a.shape)))
 y=np.where(rg.random(a.shape)<rho,abs(rg.normal(size=a.shape)),y)
 return y,2*phi(y)/conditional(y,a,s,nu,rho)
def refine(x,a,s,b,k,solve,shift=0.):
 t=np.maximum(a+shift*s,0.)
 y=solve(np.c_[x,t])
 delta=(BOUNDS[k]-y)/b
 return np.maximum(0.,t+np.clip(delta,-np.maximum(.05,s*10.),np.maximum(.05,s*10.)))
def fine_sd(a,c,s,b):
 # Propagate the slope uncertainty and the sensed change in peak location.
 return np.clip(.00014*s+.0025*abs(c-a)+1.5*(c-a)**2/b,1.e-9,s)
