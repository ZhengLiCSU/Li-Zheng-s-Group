"""First-stage and second-stage variance budgets of the directional estimator.
The estimate is the diagonal part. The experiment uses a randomly permuted systematic sample."""
from osc_cond23 import *
from scipy.optimize import minimize_scalar
def pay(c,n):
 p=np.maximum(1.e-14,c).copy()
 assert n<=len(p)+1.e-5 and n>0.
 if abs(n-len(p))<1.e-8:return np.ones_like(p)
 t=n/p.sum()
 for iteration in range(35):
  heavy=t*p>=1.
  z=(n-heavy.sum())/p[~heavy].sum()
  if abs(z-t)<1.e-12*max(1.,abs(t)):break
  t=z
 b=np.minimum(1.,t*p);assert abs(b.sum()-n)<1.e-6
 return b
def safe(x,guard=.035):
 return guard+(1.-guard)*x/np.mean(x)

coarse_keys=[16,23,30,37,44,51,58,64,71,85]
fine_keys=[44,51,58,64,71,78,85,91,92,97,98,104,105,109,111]
