"""Cross-fitted response controls. Features from proposal, linear observables, and LF+NN only."""
from pathlib import Path
import numpy as np,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'assets/code'))
from is_reference import MEANS
def fit_gaussian(z,w,shrink=.94):
 mass=w.sum()
 if mass<=0:return None
 alpha=w/mass;ne=1./(alpha@alpha)
 if ne<9:return None
 mu=alpha@z
 u=z-mu
 cov=u.T@(alpha[:,None]*u)
 ev,B=np.linalg.eigh(cov)
 ev=np.clip(shrink*ev,.055,1.35)
 return mu,(B/ev)@B.T,-.5*np.log(ev).sum()
def density_rel(theta,z):
 if theta is None:return np.ones(len(z))
 mu,inv,ld=theta
 u=z-mu
 return np.exp(ld-.5*((u@inv)*u-z*z).sum(1))
