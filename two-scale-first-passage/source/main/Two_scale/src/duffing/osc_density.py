"""Normalized broad sampling over structural and harmonic variables and conditional sampling of excitation amplitude.
The auxiliary response profile can be nonmonotone. Every amplitude interval has the original support component.
"""
from osc_slices import *
from scipy.special import ndtr,ndtri
from functools import lru_cache
from scipy.special import expit
def stepmix(u,res,spec='gentle',gamma=1.,active='tail'):
 # Piecewise constant densities relative to the N(0,1) density. Intervals use midpoint interfaces.
 # Four columns per bin would suffice; the time-critical operation is the cheap integration.
 v=(u[:,:-1]+u[:,1:])*.5
 B=np.column_stack((np.full(len(v),-np.inf),v,np.full(len(v),np.inf)))
 P=np.where(B[:,:-1]>0,ndtr(-B[:,:-1])-ndtr(-B[:,1:]),np.diff(ndtr(B),axis=1))
 assert np.all(P>=0)
 raw=(1./nom)**gamma
 raw/=raw.max()
 broad=np.zeros(P.shape);thin=broad.copy()
 for k,b in enumerate(levels):
  base={'gentle':.105,'medium':.070,'steep':.045,'net':.14,'soft':.18}[spec]
  t=(np.log(np.maximum(res,1.e-8)/b)+.02)/base
  # The second term emphasizes uncertain bin assignments. It is computed before any new HF label.
  l=ndtr(t);p=.94*l+.06*ndtr(t/2.)
  broad+=raw[k]*p
  thin+=raw[k]*np.sqrt(p*(1.-p))
 if active=='tail':w=broad
 elif active=='edge':w=thin
 elif active=='both':w=broad+.6*thin
 else:raise ValueError(active)
 w=w+1.e-9
 return B,P,w,(P*w).sum(1)
def evaluate(x,B,p,total):
 a=(x[:,None]>=B[:,1:]).sum(1)
 return p[np.arange(len(x)),a]/total

@lru_cache(None)
def params():return condparam()
def matrix(z):
 m,chi,v,sd,t=params()
 x=z[:,ORDER[:-1]]
 norm=np.sum(x*x,1)
 den=np.empty((len(z),len(m)))
 means=np.empty_like(den)
 for j in range(len(m)):
  b=x-m[j,:-1]
  den[:,j]=np.exp(t[j]+.5*(norm-np.sum((b@chi[j])*b,1)))
  means[:,j]=m[j,-1]+b@v[j]
 return den,means

def qratio(a,den,means):
 sd=params()[3]
 return np.sum(den*np.exp(.5*(a[:,None]**2-((a[:,None]-means)/sd)**2))/sd,1)/den.sum(1)

def baseline(m,rng):
 z,w=map(np.concatenate,zip(*[draw(min(8192,m-i),rng)for i in range(0,m,8192)]))
 return z,w

