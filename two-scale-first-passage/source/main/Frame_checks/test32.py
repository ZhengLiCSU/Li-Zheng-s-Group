from newframe import *
from concurrent.futures import ProcessPoolExecutor

from functools import lru_cache
@lru_cache(None)
def readfit():
 return dict(np.load('design.npz'))
def draw(p,u,rng):
 if rng is None:return t.stages(p,u)
 j=rng.permutation(len(p))
 return j[t.stages(p[j],u)]
def later(z,w,q,v,d,n,h,lf,hf,B,s,g,k=0):
 rd=np.random.default_rng([28374293,g,n,h])
 u=rd.random(2)
 adjust=np.ones(3)
 if 1<=k<=6:adjust[(k-1)//2]=.5 if k%2 else 2.
 seq=rd if k==7 else None
 r=choose(z,q,v,n,h,d,s*adjust)
 I=draw(r,u[0],seq); L,F=lf(I)
 assert np.min(r)>0 and len(np.unique(I))==n
 W=q[I]*(n/M)/r[I,None]
 used=[]
 def read(i):
  j=I[i];assert j not in used and len(used)<h;used.append(j)
  return hf(j)
 state=t.posterior7(z[I],W*t.nom/(s*adjust),t.subset(v,I),F,d['m'][I],d['s'][I],read,h)
 pilot=state['pilot']
 c,pi=next(t.select_h(state,h,[0]))
 assert np.all(pi[pilot]==1.)and (pi>0.).all()
 rest=np.setdiff1d(draw(pi,u[1],seq),pilot)
 y=np.r_[state['obs'].max(1)>=0.,np.array([read(i)for i in rest]).reshape(-1,2).max(1)>=1.]
 ix=np.r_[pilot,rest]
 assert np.array_equal(I[ix],used)and len(used)==h
 J=W[ix].T@((y-c[ix])/pi[ix])/n
 a=(W*(c-d['S'][I])[:,None]).mean(0)
 f=((w[I]/t.nom)*((L-d['j'][I])/r[I])[:,None]).sum(0)/M
 return a+J-s*(f@B[:,:3]),np.array(used)
def early(z,w,q,v,U,rep,n,h,s,B):
 d=t.screening(z,w,v,U,n)
 X=features(z,w,v,rep)
 ctrl=np.r_[(w/t.nom*d['j'][:,None]).mean(0),X.mean(0)]
 base=(q*d['S'][:,None]).mean(0)-s*(ctrl@B)
 return d,base
