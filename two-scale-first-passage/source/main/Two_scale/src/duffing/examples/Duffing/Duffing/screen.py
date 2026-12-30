"""Two-stage importance sampling using the oscillator only, prior to neural inference."""
from oscillator import solve
import json, numpy as np
from scipy.special import expit
from pathlib import Path
from functools import lru_cache
from time import perf_counter
from numba import njit

events=json.loads(Path('parameters/events.json').read_text())
levels=np.array(events['thresholds'])
nom=np.array([1.e-3,1.e-4,1.e-5])
@lru_cache
def gaussian_parameters():
 f=json.loads(Path('parameters/sampling.json').read_text())
 leaves=f['components']
 assert all(x['kind']=='gaussian' and x['defensive_epsilon']==.1 for x in leaves)
 weights=np.array(f['weights'])
 weights=weights/weights.sum()
 mu=np.concatenate([x['means'] for x in leaves])
 C=np.linalg.cholesky(np.concatenate([x['covariances'] for x in leaves]))
 pi=.9*np.concatenate([w*np.array(x['mixture_weights']) for w,x in zip(weights,leaves)])
 assert abs(pi.sum()-.9)<1.e-12
 return mu,C,pi,np.linalg.inv(C),np.log(pi)-np.log(np.diagonal(C,axis1=1,axis2=2)).sum(1)
def draw(n,rng):
 mu,C,pi,Cinv,logpi=gaussian_parameters()
 inds=rng.choice(len(mu)+1,size=n,p=np.r_[pi,.1])
 z=rng.standard_normal((n,19))
 for k in range(len(mu)):
  mask=inds==k
  z[mask]=z[mask]@C[k].T+mu[k]
 p=.5*np.einsum("ij,ij->i",z,z)
 d=np.full(n,.1)
 for m,R,l in zip(mu,Cinv,logpi):
  a=(z-m)@R.T
  d+=np.exp(l+p-.5*np.einsum("ij,ij->i",a,a))
 return z,1./d
def accept(w,peak,n,rng):
 # design scores use dimensionless nominal target levels only
 # low fidelity can underestimate peaks, especially above the larger thresholds
 s=np.sum(expit((peak[:,None]/levels-.97)/.025)/nom,axis=1)*w
 unif=.05*n/len(w)
 pi=np.full(len(w),unif)
 remain=np.ones(len(w),dtype=bool)
 for _ in range(100):
  p=s[remain]; amount=n-(~remain).sum()-unif*remain.sum()
  pi[remain]=unif+p*(amount/max(p.sum(),1.e-300))
  over=pi>1.
  if not over.any():break
  pi[over]=1.;remain[over]=False
 assert abs(pi.sum()-n)<1e-7 and pi.min()>0.
 # implicit stratification by predicted maximum demand
 order=np.argsort(peak,kind='stable')
 c=np.cumsum(pi[order]);c[-1]=n
 u=rng.random()
 selected=order[np.searchsorted(c,np.arange(n)+u,side='right')]
 assert len(set(selected))==n
 return selected,pi[selected],u
def pool(n,mult,seed):
 start=perf_counter()
 rng=np.random.default_rng(seed)
 parts=[draw(min(8192,n*mult-i),rng) for i in range(0,n*mult,8192)]
 z,w=map(np.concatenate,zip(*parts))
 mid=perf_counter()
 lf=solve(z,256)
 add=perf_counter()
 ix,pi,u=accept(w,lf,n,rng)
 return dict(z=z[ix],w=w[ix]/(mult*pi),lf=lf[ix],id0=ix,pi0=pi,u0=u,w0=w[ix],seed=np.asarray(seed),M=mult*n,
      times=np.array([mid-start,add-mid,perf_counter()-add]),raw256=(w[:,None]*(lf[:,None]>=levels)).mean(0))
