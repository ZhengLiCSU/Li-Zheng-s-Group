"""Screen latent excitation directions and sample marked amplitudes.
Every arm uses the same directional profile and the same mixed Gaussian input model.
The response is allowed to leave and re-enter the failure region along an amplitude section.
"""
from osc_fast import *
import osc_density as dist
from scipy.special import ndtr,ndtri,stdtr,stdtrit,gammaln
from scipy.optimize import minimize
from dataclasses import dataclass
from concurrent.futures import as_completed
D15=X/'D15'
def pool(seed,n,knots,res=256,source='new'):
 rng=np.random.default_rng(seed)
 z,w=dist.baseline(n,rng)
 shift=np.log(np.linalg.norm(z[:,3:],axis=1)/4.)/.45
 grid=np.linspace(1.65,5.50,knots)
 den,mu=dist.matrix(z)
 original=den.sum(1)
 np.testing.assert_allclose(original*w*dist.qratio(z[:,2],den,mu),1.,atol=1.e-10)
 y=np.empty((n,knots));z=z.copy()
 if source=='new':
  for j,r in enumerate(grid):
   z[:,2]=r-shift;y[:,j]=solve(z,res)
 else:
  with np.load(source)as f:
   np.testing.assert_allclose(shift,f['shift']);np.testing.assert_allclose(original,f['density'])
   y[:]=f['T']
 z[:,2]=0.
 return dict(z=z,mu=mu,q=original,den=den,shift=shift,grid=grid,y=y,res=res)

def band(m,i,u,base):
 z=(u[:,None]-m['root'][i])/m['sd'][i]
 # G = (dominant density / normal) / q0, in units of 1/sd
 C=m['branch'][i]*np.exp(.5*u[:,None]**2)/m['sd'][i]/base[:,None]
 return z,C
