"""Check marginalization and response-profile integrals without any held-out HF outcome.
Read the original Gaussian mixture, not the reduced precision matrices, and integrate
on the full half-line via r=4*t/(1-t). The production code uses other variables.
"""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import gammaln,ndtr,roots_legendre
root=Path(__file__).resolve().parent
if (root/'D').is_dir():root=root/'D';sys.path.insert(0,str(root))
from osc_online35 import initial29,threshold
from osc_perf26 import ratio,directions
from osc_polar20 import probcut,density
from osc_draw25 import invert, mid as log_offset
lognorm=7*np.log(2.)+gammaln(8.)
def radial(k):
 t,w=roots_legendre(k)
 t=.5*(t+1.)
 r=4.*t/(1.-t)
 weight=2.*w/(1.-t)**2*np.exp(15.*np.log(r)-lognorm)
 return r,weight
def direct(data,k):
 r,w=radial(k);w*=np.exp(-.5*r*r)
 assert abs(w.sum()-1.)<5e-13
 x=data.ravel()[:,None]-np.log(r/4.)/.45
 return (ndtr(-x)@w).reshape(data.shape),(np.exp(-.5*x*x)@w/np.sqrt(2.*np.pi)).reshape(data.shape)
def gauss_direction(z,k):
 r,w=radial(k)
 mix=json.loads((root/'examples/Duffing/Duffing/parameters/sampling.json').read_text())
 P=np.array(mix['weights'],float);P/=P.sum()
 out=np.zeros(len(z));indices=np.r_[0,1,3:19]
 # Original radius azimuth and the two structural parameters, with the independent
 # log-load coordinate removed by taking the marginal covariance submatrix.
 offset=z[:,indices].copy();offset[:,2:]=0.
 direction=z[:,indices]/4.;direction[:,:2]=0.
 assert np.max(abs(np.linalg.norm(direction,axis=-1)-1.))<1e-13
 for scale,spec in zip(P,mix['components']):
  e=spec['defensive_epsilon'];out+=e*scale
  for a,m,C in zip(spec['mixture_weights'],spec['means'],spec['covariances']):
   u=offset-np.array(m)[indices]
   L=np.linalg.cholesky(np.array(C)[np.ix_(indices,indices)])
   b=np.linalg.solve(L,u.T).T;d=np.linalg.solve(L,direction.T).T
   q=np.sum(b*b,axis=1)[:,None] - np.sum(offset*offset,axis=1)[:,None]
   q=q+2.*r*np.sum(b*d,axis=1)[:,None]+r*r*np.sum(d*d,axis=1)[:,None]
   out+=scale*(1.-e)*a/np.diag(L).prod()*(np.exp(-.5*q)@w)
 return out
def grid_check():
 rng=np.random.default_rng([1104,39020,2249])
 z=directions(256,[1751,65141,3710])
 z0=rng.normal(size=(256,19));z0[:,2]=0.;z0[:,3:]*=4./np.linalg.norm(z0[:,3:],axis=1)[:,None]
 z=np.r_[z,z0];est=ratio(z);q1=gauss_direction(z,288);q2=gauss_direction(z,448)
 s=np.r_[np.linspace(1.5,5.5,513),rng.uniform(1.5,5.5,2800)]
 a1,y1=direct(s,288);a,y=direct(s,448)
 u=np.r_[np.geomspace(1.e-15,.45,1000),1.-np.geomspace(1.e-11,.5,1000)]
 x=invert(u);p,t=direct(x,448)
 ans=dict(directions=len(z),amplitudes=len(s),angular_ratio_max_relative=float(abs(est/q2-1.).max()),
  angular_quadrature_max_relative=float(abs(q1/q2-1.).max()),direct_survival_max_abs=float(abs(probcut(s)-a).max()),
  survival_quadrature_max_abs=float(abs(a1-a).max()),survival_max_relative=float(abs(probcut(s)/a-1.).max()),
  density_max_relative=float(abs(density(s)/y-1.).max()),inverse_max_abs=float(abs(u-p).max()),
  min_proposal_ratio=float(est.min()))
 assert ans['angular_ratio_max_relative']<2e-9 and ans['angular_quadrature_max_relative']<2e-9
 assert ans['min_proposal_ratio']>=.1-1e-12
 assert max(ans[k]for k in ['direct_survival_max_abs','inverse_max_abs'])<1e-11
 return ans

def profile_check():
 from osc_perf26 import screening
 st=json.loads((root/'D26/check35.json').read_text())
 seed=st['seed']
 state=screening([712796,seed,892391,0],st['M'])
 rng=np.random.default_rng([209471,seed,22309,0]);u=rng.random(2)
 out=[]
 for k,cfg in enumerate(st['plans'][0][:2]):
  a=initial29(state,tuple(cfg),u,st['budget'])
  ids=rng.choice(len(a['Y']),80,replace=False)
  diff=[];allcount=[]
  for i in ids:
   g=a['G'][i];y=a['Y'][i]
   gr=np.r_[1.5,g,5.5];val=np.r_[y[0]-.45*(g[0]-1.5),y,y[-1]+.45*(5.5-g[-1])]
   keep=np.r_[True,np.diff(gr)>1e-13];gr=gr[keep];val=val[keep]
   for h,lim in enumerate(threshold-log_offset):
    v=val-lim
    kk=np.where(v[1:]*v[:-1]<0)[0]
    hit=gr[kk]+(gr[kk+1]-gr[kk])*abs(v[kk])/(abs(v[kk])+abs(v[kk+1]))
    bounds=np.r_[1.5,hit,5.5];mid=.5*(bounds[1:]+bounds[:-1])
    mask=np.interp(mid,gr,val)>=lim
    tail=direct(bounds,288)[0]
    diff.append(a['B'][i,h]*a['q'][i]-(-np.diff(tail)@mask+tail[-1]))
    allcount.append(len(hit))
  d=float(np.max(np.abs(diff)))
  assert d<1.e-11
  out.append(dict(arm='ST'[k],checked=len(diff),max_crossings=int(max(allcount)),max_abs_error=d))
 return out
