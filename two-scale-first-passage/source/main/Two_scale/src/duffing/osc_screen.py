"""Generate independent importance samples. Calibration uses the two cheap response grids only."""
from osc_band import *
from time import perf_counter
from functools import lru_cache
TICK=131072
@lru_cache(None)
def physics():
 sys.path.insert(0,str(DDD))
 os.chdir(DDD)
 import screen
 assert np.array_equal(screen.levels,th)
 return screen
def loc(key,j):
 return W/key/f'group{j:04d}.npz'
def atomic(p,**d):
 if p.exists():raise FileExistsError(p)
 f=p.with_suffix('.part')
 with f.open('wb')as v:np.savez(v,**d)
 os.replace(f,p)
def sampler(seed,m):
 g=np.random.default_rng(seed)
 return tuple(map(np.concatenate,zip(*[physics().draw(min(m-l,8192),g) for l in range(0,m,8192)])))
