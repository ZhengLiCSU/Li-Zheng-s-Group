"""One- and two-bandwidth joint correction with a separate equal-width two-centre comparator.
Calibration response target uses filtered peaks and a 112-history regression. No new labels."""
from joint_deploy import *
from spectrum import setx,design as basis
from fd_data import readsource
from upper_risk import bank7
from guard_proposal import fraction,gain,S7
from scipy.linalg import solve
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
CAL=S7/'calibration'
def load_spectrum(setting):
 rows,steps=[None,(24576,70),(16384,55)][setting]
 return json.loads((S7/'spectrum'/f'model_{setting}_{rows}_{steps}.json').read_text())
def center(z,w,v,L,U,setting,fam):
 # zero-mean environmental and projection features. Upper response only influences the
 # sampling density and the predicted risk. It is not substituted for any true event.
 if fam==8:
  return np.c_[w/nom*L[:,None],features(model(4096,0,False)[0],z,w,v)]
 a=keys(setting)[fam]
 T=setx(z,w,v,L,0,setting,False)
 return basis(np.array(a['P']),T,fam)[0]
@lru_cache(None)
def keys(setting):return {r['fam']:r for r in load_spectrum(setting)}
def screening(z,w,v,upper,n):
 d=environment(z,w,v,n,1)
 # Only use an upward correction for a competing mode above the lower-storey margin.
 # The numerical transfer is accurate within the indicated physical range.
 a=np.log(np.maximum(upper['peak'].max(1),1.e-12))
 ok=(z[:,0]>=0.)&(z[:,0]<=8.)&(abs(z[:,3])<=6.)&(abs(z[:,4])<=5.)
 a=np.where(ok,a,-100.)
 valid=a>d['m'][:,0]
 m=d['m'].copy();s=d['s'].copy()
 m[valid,0]=a[valid];s[valid,0]=.00065
 c=union(m,.8*s)
 d.update(m=m,s=s,S=c)
 return d
def collect_dev(j):
 z,w,v,L,F,y=readsource('archive',j)
 u=bank7(j)
 f=fraction(v,u,.5)
 q=gain(v,u['outer_weight'],u,f)
 assert q.min()>.59
 return z,w/q[:,None],v,L,u,q
def train_all(setting,fam,jn=20):
 # Coefficients are obtained by solving the regularized normal equations with
 # the predicted candidate-selection variance included.
 start=time.perf_counter()
 acc=None;pen=np.zeros((6,4,3,3))
 cov={};risk={}
 design0=['Single','Dual','Tied','Nested']
 for j in range(jn):
  z,w,v,L,U,q=collect_dev(j)
  base=screening(z,w,v,U,4096);mu=base['S']
  X=center(z,w,v,L,U,setting,fam)
  Y=w/nom*mu[:,None]
  Z=np.c_[np.ones(len(X)),Y,X]
  R=Z.T@(q[:,None]*Z)
  acc=R if acc is None else acc+R
  V=w/nom*(L-base['j'])[:,None]
  for k,(n,h)in enumerate((n,h)for n in ns for h in hs):
   base['b']=model(n,0,False)[2]
   for r,cm in enumerate(design0):
    # Calibration budgets are evaluated in expectation under a common proposal.
    rho=candidate(z,w,v,n,h,base,cm)
    pen[k,r]+=V.T@((q*(1./rho-1.))[:,None]*V)
 norm=acc[0,0]
 K=acc[1:,1:]/norm-np.outer(acc[0,1:],acc[0,1:])/norm**2
 K1=K[3:,:3];K0=K[3:,3:]
 # Fit the same control for all candidate allocations.
 bulk=[];loss=[]
 for k in range(6):
  P=K0.copy();P[:3,:3]+=pen[k].mean(0)/norm
  factor=.0001
  d=np.ones(len(P))
  if fam==8:d=np.maximum(.02,np.diag(P));factor=.0007
  beta=solve(P+factor*np.diag(d),K1,assume_a='pos')
  v=K[:3,:3].diagonal()+(beta*(P@beta-2.*K1)).sum(0)
  loss.append(100*np.sqrt(v.mean()/M));bulk.append(beta)
 out=CAL/f'fit_{setting}_{fam}_{jn}.npz'
 save(out,coef=np.stack(bulk),risk=np.asarray(loss),n=jn,family=fam,setting=setting)
 return setting,fam,jn,round(time.perf_counter()-start),np.round(loss,5)
def fit(nw,setting,jn):
 tasks=[(setting,fam,jn) for fam in [8,0,1,2,3,4]]
 if nw==1:
  for job in tasks:print(*train_all(*job),flush=True)
 else:
  with ProcessPoolExecutor(nw)as ex:
   for f in as_completed([ex.submit(train_all,*job)for job in tasks]):
    print(*f.result(),flush=True)
