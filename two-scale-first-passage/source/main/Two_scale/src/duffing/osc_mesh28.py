"""Refine the coarse responses by equidistributing a proxy for the integral
of the conditional interpolation error. No change to the 256-step equation or candidate cost."""
from osc_inform28 import *
from numba import njit
from concurrent.futures import ProcessPoolExecutor,as_completed
import time
M28=256
U28=1.5+(np.arange(M28)+.5)*4./M28

# Deliberately small set of theoretically distinct rules, no validation inputs.
CFG=[(1.,1.,1/3,0),(.65,.1,1/3,1),(.85,.3,.5,0),(1.35,.05,1/3,2),(.65,.05,.5,2),(1.3,1.,.4,1)]
def response_batch(z,G,n=256):
 return np.concatenate([response(z[i:i+512],G[i:i+512],n)for i in range(0,len(z),512)])
