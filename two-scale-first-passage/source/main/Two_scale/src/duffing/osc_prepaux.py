"""Auxiliary control means from independent, coarse 256-interval outputs only.
For each new block, all draws and screens are charged explicitly. No HF data may be opened here."""
from osc_fast import *
from osc_gold_fast import exact_peaks
def unit(seed):
 z,w=sampler(seed,TICK)
 v=solve(z,256,128)
 assert np.isfinite(v).all() and v.min()>0.
 d,p,k=features(v)
 return (w@p/TICK,w@(v[:,None]>=th)/TICK,np.array([w.mean(),v.max()]))
