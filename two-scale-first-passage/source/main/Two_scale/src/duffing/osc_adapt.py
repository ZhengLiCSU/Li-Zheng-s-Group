"""Fit residual second moments by handling the probability floor and saturation exactly.
Optimization uses only differences between the 256 and 640 grid on separate training inputs."""
from osc_stage2 import *
from scipy.optimize import minimize
ROOT=W/'tr2'
def raw(key,j):
 f=np.load(loc(key,j))
 a=f['z'];lf=f['lf'];w=f['w'];nn,A=net(key,j,lf)
 d,p,k=features(lf)
 amp=.45*a[:,2]+np.log(np.linalg.norm(a[:,3:],axis=1)/4)
 # The fluctuation of the neural-network residual is known before any 640-grid solves.
 c=np.arcsinh(np.log(nn/lf)/.01)
 h=(amp-np.array([1.20,1.65,1.92])[k]+.012*d)/.16
 v=np.array([8.,15.,22.])[k]
 L=w/nom[k]
 fields=np.stack([d,np.log(np.maximum(L,1.e-19)/v),np.clip(h,-3.,3.),np.clip(c,-3.,3.),A,a[:,0],a[:,1]],1)
 return fields,w,k,p
def fixture(j):
 s,w,k,p=raw('train_lf',j)
 u=np.load(loc('train_lf',j))['fine']
 # Take the sum across all three thresholds. No use of HF outcomes for calibration.
 return s,k,np.sum((w[:,None]/nom*((u[:,None]>=th)-p))**2,1)
def group(mode):
 s,k,y=map(np.concatenate,zip(*[fixture(j)for j in range(20)]))
 for m in range(3):
  x=s[k==m];u=y[k==m];L=len(x)
  # Coarsen for training only. Always use the exact continuous features in application.
  C=[np.round(22*np.arcsinh(x[:,0]/2)),np.round(4*x[:,1])]
  if mode>=1:C.extend([np.round(2*x[:,2])])
  if mode>=2:C.extend([np.round(1.5*x[:,3]),x[:,4]])
  if mode>=3:C.extend([np.round(x[:,5]),np.round(x[:,6])])
  a,b=np.unique(np.stack(C,1),axis=0,return_inverse=True)
  count=np.bincount(b)
  means=np.stack([np.bincount(b,weights=v)/count for v in x.T],1)
  z=np.bincount(b,weights=u)
  assert abs(z.sum()-u.sum())<1.e-7
  print('compression',m,mode,len(count),L,flush=True)
  atomic(ROOT/f'm{mode}t{m}.npz',x=means,e=z,C=count.astype(float))
@njit(cache=True)
def calc(x,a,double,kind,cols,boost,out):
 # Nth component is a kernel in standardised log distance, including its spatial envelope.
 M=len(x);K=1+double
 A=a[:K*cols].reshape(K,cols)
 gamma=0. if kind==0 else np.exp(a[-2])
 score=np.empty(M)
 for i in range(M):
  v=0.
  for k in range(K):
   s=A[k,0]+(A[0,0] if k==1 else 0.)
   b=A[k,1]
   l=x[i,1] if not boost else 0.
   if boost:
    for t in range(2,cols):l+=x[i,t-1]*A[k,t]
   if k==1:l+=a[K*cols]
   width0=np.exp(s)
   z=(x[i,0]-b)/width0
   if kind==0:
    val=l-.5*z*z;der=z
   elif kind==1:
    val=l-.5*(1+gamma)*np.log1p(z*z/gamma);der=(1+gamma)*z/(gamma+z*z)
   else:
    ab=np.sqrt(z*z+1.e-5);val=l-ab;der=z/ab
   val=np.exp(min(60.,val));v+=val
   out[k,0,i]=val
   out[k,1,i]=der*z
   out[k,2,i]=der/width0
   if kind==1:out[k,3,i]=-.5*gamma*np.log1p(z*z/gamma)+.5*der*z
  score[i]=v
 return score
@njit(cache=True)
def obj(a,x,C,E,H,double,kind,cols,boost,cost,prior):
 out=np.zeros((1+double,4,len(x)))
 score=calc(x,a,double,kind,cols,boost,out)
 eps=np.exp(a[-1]);low=eps*H/C.sum()
 p=allocate_weighted(score,C,H,eps)
 g=np.zeros(len(a))
 ss=loss=pu=0.
 for i in range(len(p)):
  b=p[i];loss+=E[i]*(1./b-1.)
  if b>low*(1.+1.e-10) and b<1.:
   ss+=E[i]/b;pu+=C[i]*b
 g0=ss/max(pu,1.e-35)
 for i in range(len(p)):
  if p[i]==1.:continue
  v=(p[i]*C[i]*g0-E[i]/p[i])/loss
  if p[i]<=low*(1.+1.e-10):
   g[-1]+=v;continue
  for k in range(1+double):
   t=v*out[k,0,i]/max(score[i],1.e-180)
   off=k*cols
   g[off]+=out[k,1,i]*t
   g[off+1]+=out[k,2,i]*t
   if boost:
    for f in range(2,cols):g[off+f]+=t*x[i,f-1]
   if k==1:
    g[0]+=out[k,1,i]*t;g[2*cols]+=t
   if kind==1:g[-2]+=out[k,3,i]*t
 diff=a-prior
 return np.log(loss)+np.sum(cost*diff*diff),g+2.*cost*diff
def job(job):
 mode,m,n,kind,multi,stack,extra=job
 f=np.load(ROOT/f'm{mode}t{m}.npz')
 x,C,E=[f[tag]for tag in ('x','C','e')]
 H=20*amounts(n)[m]/stack
 cols=[3,4,6,8][mode]
 if extra==0:cols=2
 K=1+multi
 a0=[0.,-.3]+([1.]+[0.]*(cols-3) if extra else [])
 lower=[(-2.8,3.2),(-6.,6.)]+([(.0,2.0)]+[(-2.5,2.5)]*(cols-3)if extra else [])
 if K>1:
  bds=lower+[(np.log(1.5),np.log(80.)),(-15,15)]+lower[2:]+[(-10.,3.)]
  x0=a0+[1.8,-1.]+a0[2:]+[-2.]
 else:
  x0=a0;bds=lower
 if kind==1:
  x0+=[.65];bds+=[(-3.,5.)]
 x0+=[-2.];bds+=[(-8.,-.04)]
 start=np.array(x0)
 cost=np.zeros(len(start))
 if extra:
  for i in range(K):cost[i*cols+2:i*cols+cols]=.0015
 cost[1]=.00005
 def fun(a):
  return obj(a,x,C,E,H,multi,kind,cols,extra,cost,start)
 choices=[]
 for j in [0,1,2]:
  a=start.copy();a[0]=[.05,.45,-.25][j];a[-1]=[-2.,-.58,-4.][j]
  if K>1:
   a[cols:cols+2]=[(1.8,-1.),(.9,-3.5),(2.5,.32)][j]
   if extra:a[cols+2]=[.75,1.15,.24][j]
  if kind==1:a[-2]=[.65,2.3,-1.22][j]
  res=minimize(fun,a,method='L-BFGS-B',jac=True,bounds=bds,options={'maxiter':90,'ftol':1.e-10})
  choices.append(res)
 ans=min(choices,key=lambda q:q.fun)
 return dict(mode=mode,kind=kind,multi=multi,cols=cols,a=ans.x.tolist(),boost=extra,train=100*np.exp(.5*ans.fun)/np.sqrt(20)/TICK,m=m,n=n,stack=stack)
def tag(mode,stack,extra):
 return ROOT/f'fit{mode}_{stack}_{extra}.json'
def fit(mode,stack,extra,nw):
 if not (ROOT/f'm{mode}t2.npz').exists():group(mode)
 jobs=[(mode,m,n,kind,r,stack,extra) for n in (2048,4096,8192)for m in range(3)for kind in range(3)for r in range(2)]
 t=perf_counter()
 print('warmup',job(jobs[0]),flush=True)
 with ProcessPoolExecutor(nw)as v:y=list(v.map(job,jobs))
 assert not tag(mode,stack,extra).exists()
 tag(mode,stack,extra).write_text(json.dumps(y))
 print('time',perf_counter()-t,flush=True)
 r=np.array([d['train']for d in y]).reshape(3,3,3,2)
 print('best single,dual,relative benefit')
 for k in range(3):
  for m in range(3):
   v=r[k,m].min(0);print(k,m,v.round(3),np.round(100*(1-v[1]/v[0]),2),np.argmin(r[k,m],0),flush=True)
