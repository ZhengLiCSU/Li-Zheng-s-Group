"""Paired prospective decisions, and an evaluator that can also integrate a uniform start.
The decision functions cannot read the held-out oscillator archive."""
from osc_adapt_test import *
def inputs(key,j):
 x,w,k,p=raw(key,j)
 f=np.load(loc(key,j))
 return x,w,k,p,f['lf'],f['fine'],f['seed']

def sample_population(data,rulelist,seed,phase_reps=1):
 x,w,k,p,lf,med,st=data
 strata=make_strata(x,w,k)
 # Selection is completed without seeing LF640, LF1280 or the HF archive.
 for a,n in enumerate([2048,4096,8192]):
  rg=np.random.default_rng([*st,seed,n,4117])
  U=rg.random((phase_reps,3))
  U2=rg.random((phase_reps,2))
  for label,rule in enumerate(rulelist):
   scheme=plans(strata,rule[a],n)
   draws=[select(scheme,u,w)for u in U]
   yield a,n,label,scheme,draws,U2

def auxiliary(key,l):
 if l==1:return np.zeros(3)
 ref=W/('aux_'+key.split('_')[0])
 return np.asarray([np.load(ref/f'group{j:04}.npz')['prob'][:l-1].sum(0)for j in range(len(list(ref.glob('group*.npz'))))])

def rulelist(mode=2,which=0):
 z=fitted(mode,1,1)
 return [z[:,:,which,a]for a in range(2)]
