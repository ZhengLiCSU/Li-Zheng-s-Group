"""Conditional Gaussian proposal on wind/phase cells.

For cell c the score model a+b^T y in the 36 remaining coordinates supplies
the density phi(y) Phi((a+b^T y)/tau) / Phi(a/sqrt(b^T b+tau^2)). Both
the sampling distribution and the IS denominator use the exact normalizer.
"""
import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri_exp, logsumexp

from is_reference import D, MEANS, standard_logpdf, truncated_above

FREE = np.asarray([1,2,3,4]+list(range(6,D)))
def cell_geometry(edges,mu):
    lo,hi = edges[:-1]-mu, edges[1:]-mu
    # Avoid cancellation in the upper tail.
    p = np.where(lo>0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))
    if not (np.all(p>0) and np.isclose(p.sum(),1.)):
        raise ValueError("Invalid normal partition.")
    first = mu+(np.exp(-.5*lo**2)-np.exp(-.5*hi**2))/(np.sqrt(2.*np.pi)*p)
    return p,first

def truncated_cell(edges,mu,cell,rng):
    lo,hi = edges[cell]-mu, edges[cell+1]-mu
    flip = lo>0
    a,b = np.where(flip,-hi,lo),np.where(flip,-lo,hi)
    u = rng.random(len(cell))
    p = (1-u)*ndtr(a)+u*ndtr(b)
    if np.any(p<=0) or np.any(p>=1):
        raise ArithmeticError("Invalid probability at a cell endpoint.")
    x = ndtri_exp(np.log(p))
    return mu+np.where(flip,-x,x)
