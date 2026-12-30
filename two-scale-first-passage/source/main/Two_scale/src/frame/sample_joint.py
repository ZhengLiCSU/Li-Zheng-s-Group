"""Matched 2x2 experiment for the two scales of candidate generation.
No change to the original positive-density component or to any mechanics.
"""
from condlaw import *
from environment_design import read_design
from scipy.special import log_ndtr
from is_reference import truncated_above
from concurrent.futures import ProcessPoolExecutor
from generate import save
def env_conditional(z,rng):
 # Sample conditional tangent mixture at a given v.
 s=get();B=s.bank
 for i in range(0,len(z),128):
  a=z[i:i+128];n=len(a)
  idx=B.index(a)
  N0=B.N[idx,:,:4];N=B.N[idx,:,4:]
  loc=np.einsum('ij,ikj->ik',a[:,1:5],N0)-B.B[idx]
  ns=(N*N).sum(2)
  logs=[]
  for pi,q in zip(s.prob,s.base.q[1:]):
   c=log_ndtr((loc+q.shift)/np.sqrt(ns+q.tau**2))
   logs.append(np.log(pi)+q.logratio[idx,None]+np.log(q.factor[idx])+c)
  logs=np.column_stack(logs)
  val=np.exp(logs-logs.max(1,keepdims=True)).cumsum(1)
  pick=(rng.random((n,1))*val[:,-1:]>=val).sum(1)
  j,h=np.divmod(pick,ns.shape[1])
  tau=np.array([q.tau for q in s.base.q[1:]])[j]
  shift=np.array([q.shift for q in s.base.q[1:]])[j]
  rows=np.arange(n)
  vec=N[rows,h];sd=np.sqrt(ns[rows,h]+tau**2)
  threshold=-(loc[rows,h]+shift)/sd
  r=truncated_above(threshold,rng)
  Y=a[:,6:]
  b=((vec*Y).sum(1)+tau*rng.normal(size=n))/sd
  Y+=((r-b)/sd)[:,None]*vec
def base_marginal(z,rng):
 s=get();tags=rng.choice(len(s.prob),len(z),p=s.prob)
 for j,q in enumerate(s.base.q[1:]):
  ix=tags==j
  if ix.any():z[ix,:6]=q.sample(ix.sum(),rng)[:,:6]
def smooth_conditional(z,rng):
 s=get()
 env=rng.random(len(z))<(s.mass[1]/(1.-s.mass[0]))
 a=z[env];env_conditional(a,rng);z[env]=a
 a=z[~env]
 for j in range(0,len(a),32):s.draw_h(a[j:j+32],rng,True)
 z[~env]=a
def plan(z,stats,prior,eta=.05,design=D/'outer_law.npz'):
 original,env,alpha,J,p0,broad=prior
 s=get();base=s.mass[0]
 theta,parts,c=read_design(design)
 gs=np.stack([ratio(z,p)for p in parts],1)
 g=gs@c;L=stats['hit']
 keep=eta*original+(1.-eta)*base*p0
 adapt=(1.-eta)*(1.-base)
 laws={'old':original,'marginal':keep+adapt*g*J,'conditional':keep+adapt*env*L,'joint':keep+adapt*g*L}
 np.testing.assert_allclose(keep+adapt*env*J,original,rtol=1e-10)
 return laws,gs
def candidates(n,seed,kind='joint',eta=.05,level=1.,design=D/'outer_law.npz'):
 """Independent, deterministically split random streams. Shares coverage rows across the three new laws."""
 s=get()
 theta,parts,c=read_design(design)
 R=[np.random.default_rng([*seed,i])for i in range(8)]
 z=sample(n,theta,R[0])
 subset=R[1].random(n)
 original=subset<eta;ref=(~original)&(subset<eta+(1.-eta)*s.mass[0])
 fresh=~(original|ref)
 if original.any():z[original]=s.sample(int(original.sum()),R[2])
 if ref.any():z[ref]=s.ref.sample(int(ref.sum()),R[3])
 if kind in ('old','conditional'):
  a=z[fresh];base_marginal(a,R[4]);z[fresh]=a
 if kind in ('old','marginal'):
  a=z[fresh];smooth_conditional(a,R[5]);z[fresh]=a
 stats=exchange(z,fresh&(kind in ('conditional','joint')),R[6].random((n,3)),threshold=level)
 prior=proxy(z)
 laws,gs=plan(z,stats,prior,eta,design)
 whole=laws[kind]
 w=np.exp(z[:,:1]*MEANS-.5*MEANS**2)/whole[:,None]
 assert np.isfinite(w).all() and np.min(w)>0.
 stats.update(likelihoods=np.column_stack(list(laws.values())),whole=whole,original=original,ref=ref,gs=gs,
               alpha=prior[2],mix=prior[3],env=prior[1],old=prior[0],qref=prior[4])
 return z,w,stats
