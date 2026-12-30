"""Online path for the nonlinear 45-storey experiment.
Use the calibrated coefficient arrays and fixed profiles only. An externally
supplied HF callback is queried exactly h times, including every pilot."""
from frame_screen18 import *
from generate import FineNet,signals,peaks,Plane
from functools import lru_cache
@lru_cache(None)
def design18():
 with np.load(W18/'fit_16.npz') as fit, np.load(W18/'mix16.npz') as mix:
  names=fit['arms'].tolist()+['BothTied']
  coef=np.concatenate([fit['coef'],mix['coef'][None]])
 return names,coef
def value18(z,w,v,traces,n,h,treatment):
 ix=COMB.index((n,h));arms,coef=design18()
 b=coef[arms.index(treatment),ix]
 H=columns18(z,w,v,traces,modelset(2),16)
 # Deliberately common, full matrix multiplication for all arms, including zero loadings.
 return H@b[3:]*nom,b[:3]
def estimate18(z,w,v,U,traces,n,h,treatment,phases,lf,hf,C='Single',H='Normal',details=False):
 assert len(z)==M and n in ns and h in hs
 d=screening(z,w,v,U,n)
 B,slope=value18(z,w,v,traces,n,h,treatment)
 base=(w*d['S'][:,None]-B-projection(w,d['j'],slope)).mean(0)
 r=candidate(z,w,v,n,h,d,C);I=stages(r,phases[0])
 assert np.all((r>0.)&(r<=1.)) and abs(r.sum()-n)<1.e-7 and len(np.unique(I))==n
 L,F=lf(I)
 W=w[I]*(n/M)/r[I,None]
 used=[]
 def read(i):
  k=int(I[i])
  if k in used or len(used)>=h:raise RuntimeError('invalid HF request')
  used.append(k)
  return hf(k)
 st=posterior7(z[I],W,subset(v,I),F,d['m'][I],d['s'][I],read,h)
 pilot=st['pilot']
 c,pi=next(select_h(st,h,[HNAMES.index(H)]))
 assert np.all((pi>0.)&(pi<=1.)) and np.all(pi[pilot]==1.)and abs(pi.sum()-h)<1.e-7
 ids=stages(pi,phases[1]);rest=np.setdiff1d(ids,pilot)
 I1=np.r_[pilot,rest]
 y=np.r_[st['obs'].max(1)>=0.,np.array([read(i)for i in rest]).reshape(-1,2).max(1)>=1.]
 assert np.array_equal(I[I1],used)and len(used)==h
 G=(W*(c-d['S'][I])[:,None]-projection(W,L-d['j'][I],slope)).mean(0)
 J=W[I1].T@((y-c[I1])/pi[I1])/n
 result=base+G+J
 assert np.isfinite(result).all()
 if details:return result,dict(first=base,update=G,residual=J,I=I,hf=I[I1],pilot=I[pilot],pi=pi[I1],rho=r[I[I1]],Y=y,c=c[I1])
 return result
