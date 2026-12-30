"""Conditional unequal-probability selection of systematic samples.
The base approximation and the final residual are common. Only the design over
the N possible samples changes between the one- and two-resolution arms.
"""
from dual_design import *
from math import gcd
def score(v,m):
 # Each column i contributes to exactly m cyclic phases, starting at im (mod N).
 r,n=v.shape
 starts=np.arange(n,dtype=np.int64)*m%n
 loc=(starts[None,:]+np.arange(r,dtype=np.int64)[:,None]*n).ravel()
 mass=np.bincount(loc,weights=v.ravel(),minlength=r*n).reshape(r,n)
 cs=np.cumsum(np.hstack([np.zeros((r,1)),mass[:,-m+1:],mass]),axis=1)
 return (cs[:,m:]-cs[:,:-m])/m
