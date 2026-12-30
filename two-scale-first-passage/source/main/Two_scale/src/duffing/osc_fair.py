"""Bandwidth regression. The two components can be forced to have the same width or the same location."""
from osc_adapt import *
@njit(cache=True)
def calc(x,a,double,kind,cols,boost,out):
 # Nth component is a kernel in standardised log distance, including its spatial envelope.
 M=len(x);K=1+double
 A=a[:K*cols].reshape(K,cols)
 gamma=0. if kind not in(1,3) else np.exp(a[-2])
 score=np.empty(M)
 for i in range(M):
  v=0.
  for k in range(K):
   s=A[k,0]+(A[0,0] if k==1 else 0.)
   b=A[k,1]
   for t in range(cols-2):s+=a[K*cols+double+t]*min(3.,max(-3.,x[i,t+1]))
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
   elif kind==3:
    ab=np.sqrt(z*z+1.e-5);term=ab**gamma;val=l-term;der=gamma*z*term/(z*z+1.e-5)
   else:
    ab=np.sqrt(z*z+1.e-5);val=l-ab;der=z/ab
   val=np.exp(min(60.,val));v+=val
   out[k,0,i]=val
   out[k,1,i]=der*z
   out[k,2,i]=der/width0
   if kind==3:out[k,3,i]=-gamma*term*np.log(ab)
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
   for f in range(cols-2):g[(1+double)*cols+double+f]+=out[k,1,i]*t*min(3.,max(-3.,x[i,f+1]))
   if kind in (1,3):g[-2]+=out[k,3,i]*t
 diff=a-prior
 return np.log(loss)+np.sum(cost*diff*diff),g+2.*cost*diff
def job(job):
 mode,m,n,kind,family,stack,extra=job
 multi=int(family!=0)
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
 x0+=[0.]*(cols-2);bds+=[(-.65,.65)]*(cols-2)
 if family==2:bds[cols]=(0.,0.);x0[cols]=0.
 if family==3:bds[cols+1]=bds[1]
 if kind==3:
  x0+=[-.25];bds+=[(-1.6,1.0)]
 if kind==1:
  x0+=[.65];bds+=[(-3.,5.)]
 x0+=[-2.];bds+=[(-8.,-.04)]
 start=np.array(x0)
 cost=np.zeros(len(start))
 if extra:
  for i in range(K):cost[i*cols+2:i*cols+cols]=.0015
 cost[1]=.00005
 cost[K*cols+multi:K*cols+multi+cols-2]=.008
 def fun(a):
  if family==3:
   a=a.copy();a[cols+1]=a[1]
  value,grad=obj(a,x,C,E,H,multi,kind,cols,extra,cost,start)
  if family==3:grad[1]+=grad[cols+1];grad[cols+1]=0.
  return value,grad
 choices=[]
 for j in [0,1]:
  a=start.copy();a[0]=[.05,.45,-.25][j];a[-1]=[-2.,-.58,-4.][j]
  if K>1:
   a[cols:cols+2]=[(1.8,-1.),(.9,-3.5),(2.5,.32)][j]
   if extra:a[cols+2]=[.75,1.15,.24][j]
  if family==2:a[cols]=0.
  if kind==1:a[-2]=[.65,2.3,-1.22][j]
  res=minimize(fun,a,method='L-BFGS-B',jac=True,bounds=bds,options={'maxiter':90,'ftol':1.e-10})
  choices.append(res)
 ans=min(choices,key=lambda q:q.fun)
 if family==3:ans.x[cols+1]=ans.x[1]
 return dict(family=family,mode=mode,kind=kind,multi=multi,cols=cols,a=ans.x.tolist(),boost=extra,train=100*np.exp(.5*ans.fun)/np.sqrt(20)/TICK,m=m,n=n,stack=stack)

def fpath(mode,stack):
 return ROOT/f'fair{mode}_{stack}.json'
