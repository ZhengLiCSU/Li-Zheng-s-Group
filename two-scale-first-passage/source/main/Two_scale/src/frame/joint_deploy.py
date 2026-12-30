"""Budget constrained candidate and HF inclusion. No response bank is needed in deployment."""
from hf_loo import *
from joint_fit import apply,folder
from f5_score import rho as plateau
from f2_calibration import predict
CNAMES=['Single','Dual','Tied','Centered','Single_no_bg','Dual_no_bg','W5','W2','Energy','Nested']
HNAMES=['Normal','Mixture']
@lru_cache(None)
def get_laws(n,h):
 return json.loads((folder/f'fit_{n}_{h}_1_3.json').read_text())
def plan(z,w,v,n):
 a=environment(z,w,v,n,1)
 c=union(a['m'],a['s']*.8)
 J=projection(w,a['j'],a['b'])
 a['base']=(w*c[:,None]-a['B']-J).mean(0)
 a['S']=c
 return a
def candidate(z,w,v,n,h,d,tag):
 assert tag in CNAMES
 if tag in CNAMES[:6]:return apply(n,z,w,v,d,get_laws(n,h)[CNAMES.index(tag)])
 if tag=='W5':return plateau(z,w,v,n,0)
 if tag=='W2':return predict(z,w,v,n,0)[-1]
 if tag=='Nested':return prices(z,w,v,d,n,h)[0]
 if tag=='Energy':
  c=d['S'];f=protect(z,w,v['peak'])
  a=np.sum(((w/nom)@d['b'])**2,1)*d['g']
  b=np.sum((w/nom)**2,1)*c*(1.-c)
  u=np.sqrt(a+b)
  p=np.ones(len(z))
  p[~f]=allocation(u[~f],n-f.sum(),.01)
  return p
 raise KeyError(tag)
def deploy(z,w,v,n,h,cs,hs0,phases,observeLF,observeHF,info=False):
 assert len(z)==M and h in hs and n in ns
 d=plan(z,w,v,n)
 r=candidate(z,w,v,n,h,d,cs);I=stages(r,phases[0])
 L,F=observeLF(I)
 W=w[I]*(n/M)/r[I,None]
 used=[]
 def read(i):
  k=int(I[i])
  if k in used or len(used)>=h:raise RuntimeError('invalid HF request')
  used.append(k);return observeHF(k)
 state=state0(z[I],W,subset(v,I),F,d['m'][I],d['s'][I],read,h)
 pilot=state['pilot']
 assert np.array_equal(I[pilot],used)
 c,pi=next(select_h(state,h,[HNAMES.index(hs0)]))
 selection=stages(pi,phases[1])
 ix=np.setdiff1d(selection,pilot)
 m0=state['obs'].max(1)>=0.
 rest=np.array([read(int(i))for i in ix]).reshape(-1,2).max(1)>=1.
 ii=np.r_[pilot,ix];Y=np.r_[m0,rest]
 assert len(set(used))==h and set(used)==set(I[selection])
 a=(W*(c-d['S'][I])[:,None]-projection(W,L-d['j'][I],d['b'])).mean(0)
 b=W[ii].T@((Y-c[ii])/pi[ii])/n
 value=d['base']+a+b
 if info:return value,dict(I=I,indices=I[ii],rho=r[I[ii]],pi=pi[ii],control=c[ii],event=Y,pilot=I[pilot],base=d['base'],candidate=a,correction=b)
 return value
def online(n,h,arm,final,seed):
 t=time.perf_counter();z,w,v=candidates(M,[836419,371972,seed],'joint');ts=time.perf_counter()
 model=Plane();net=FineNet(100)
 def obs(I):
  l=slices(z[I],2).mean(1)
  F=np.array([signals(*net.both(a))for a in z[I]])
  return l,F
 def hf(i):return peaks(model.simulate(z[i]))
 u=np.random.default_rng([382716,seed,n,h]).random(2)
 P,a=deploy(z,w,v,n,h,arm,final,u,obs,hf,True)
 print(n,h,arm,final,seed,len(a['I']),len(a['indices']),P,'seconds',ts-t,time.perf_counter()-ts)
