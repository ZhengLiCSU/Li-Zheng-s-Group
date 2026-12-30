from pathlib import Path
import numpy as np,time,sys,json
from functools import lru_cache
from numba import njit
from scipy.optimize import minimize
from scipy.special import ndtr
from design import D,allocation
from concurrent.futures import ProcessPoolExecutor,as_completed
R=D/'crossing_width'
@njit(cache=True)
def allocate_weighted(u,C,n,eps):
 M=C.sum()
 lower=eps*n/M
 u=np.maximum(u,1.e-36*max(u.max(),1.e-63))
 p=u.copy()
 t=n/(u@C+1.e-180)
 lo=0.;hi=1./u.min()
 for _ in range(100):
  actual=0.;s=0.
  for j in range(len(u)):
   if u[j]*t>=1.:p[j]=1.
   elif u[j]*t<lower:p[j]=lower
   else:
    p[j]=u[j]*t
    s+=u[j]*C[j]
   actual+=C[j]*p[j]
  if abs(actual-n)<max(n*1.e-13,3.e-10):return p
  if actual>n:hi=t
  else:lo=t
  q=t+(n-actual)/max(s,1.e-220)
  if q<=lo or q>=hi:
   q=np.sqrt(lo*hi) if lo>0. else .5*hi
  t=q
 return p

@njit(cache=True)
def calc(x,a,double,kind,cols,boost,out):
  # Each component is a kernel in standardised log distance, including its spatial envelope.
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

nom=np.array([.00245,.00043,3.1e-5])
def covars(z,w,peak,m,s,nfeat):
 d=np.log(peak.max(1))
 mass=np.log(np.maximum(np.linalg.norm(w/nom,axis=1)/1.8,1.e-9)).clip(-5.,5.)
 a=np.log(np.maximum(s/.17,1.e-7)).clip(-5,4)*.5
 count=np.log(np.maximum(m,1.)).clip(0,2)
 drift=1.*(peak.argmax(1)==1)
 k=np.abs(np.log(peak[:,0]/peak[:,1]))
 x=np.column_stack([d*1.e3,mass,a,count,drift,z[:,0]-4.,np.log(np.clip(k,.005,.99)/.25)*.5])
 return np.ascontiguousarray(x[:,:nfeat])
def protect(z,w,peak):
 return ((z[:,0]<0.)|(z[:,0]>7.)|(np.abs(z[:,3])>6.)|(np.abs(z[:,4])>6.)|((peak.max(1)<1.) & (peak[:,1]>.63)))
def extract(k=0,tag='joint'):
 t=np.load(D/'dev/scope20.npz')
 Q=t[tag]
 w=t['w']/Q[:,None];z=t['z'];peak=t['peak'];m=t['m'];s=t['s']
 B=(t['G']/Q[:,None]-1.)*t['T']
 A=(peak.max(1)>=1.).astype(float)
 L=t['line']
 if k==0:
  # The observed proxy discrepancy, not the evaluation truth.
  from resolution import fit
  cen,sd=fit()
  p=ndtr((np.log(peak[:,::-1])+cen)/sd)
  Y=p[:,1]+(1.-p[:,1])*p[:,0]
 elif k==1:Y=1.*(t['y'].max(1)>=1)
 elif k==2:Y=1.*(t['a'].max(1)>=1)
 elif k==3:Y=A
 return z,w,peak,m,s,Q,B,A,L,Y
def scaleinfo(M,n,lam,num,tag='joint',coarse=True,k=0):
 z,w,peak,m,s,Q,B,A,L,Y=extract(k,tag)
 x=covars(z,w,peak,m,s,num)
 protect0=protect(z,w,peak)
 ok=~protect0
 xx=x[ok];c=Q[ok]
 H=Q.sum()*n/M-Q[~ok].sum()
 fac=((w/nom)**2).mean(1)*Q
 v=Y*(1.-Y)+(Y-A-lam*L)**2
 e=(fac*v)[ok]
 if coarse:
  bins=[np.round(6*np.arcsinh(xx[:,0]*5)),np.round(xx[:,1]*2)]
  if num>=3:bins.append(np.round(xx[:,2]*1.5))
  if num>=4:bins.append(np.minimum(3.,np.round(np.exp(xx[:,3]))))
  if num>=5:bins.append(xx[:,4])
  if num>=6:bins.append(np.round(xx[:,5]))
  if num>=7:bins.append(np.round(xx[:,6]))
  _,j=np.unique(np.column_stack(bins),axis=0,return_inverse=True)
  C=np.bincount(j,weights=c)
  E=np.bincount(j,weights=e)
  x0=np.stack([np.bincount(j,weights=a*c)/C for a in xx.T],1)
 else:x0,C,E=xx,c,e
 assert H>0
 return np.ascontiguousarray(x0),C,E,H
def kernel(x,fit):
 out=np.empty((1+fit['double'],4,len(x)))
 return calc(np.ascontiguousarray(x),np.array(fit['a']),fit['double'],fit['kind'],fit['cols'],True,out)

def param(x,C,E,H,fam,kind,starts=3,iters=85):
 cols=x.shape[1]+1
 k=1+int(fam!=0)
 base=[1.,0.]+[0.]*(cols-4)
 low=[(0.,2.4)]+[(-2.3,2.3)]*(cols-3)
 unit=[.0,.0]+base
 bounds=[(-3.,7.5),(-10.,240.)]+low
 if k==2:
  unit=unit+[5.,40.]+base+[-1.5]
  bounds=bounds+[(np.log(1.5),9.),(-10.,300.)]+low+[(-13.,7.)]
  if fam==2:bounds[cols]=(0.,0.)
  if fam==3:bounds[cols+1]=(0.,0.);unit[cols+1]=0.
 unit+=[0.]*(cols-2);bounds+=[(-.9,.9)]*(cols-2)
 if kind==3:unit+=[-.25];bounds+=[(-2.5,1.2)]
 if kind==1:unit+=[.65];bounds+=[(-3.,5.)]
 unit+=[-2.];bounds+=[(-7.,-.02)]
 start=np.array(unit)
 cost=np.zeros_like(start)
 for j in range(k):cost[j*cols+2:j*cols+cols]=.0006
 cost[k*cols+k-1:k*cols+k-1+cols-2]=.0014
 def f(a):return obj(a,x,C,E,H,k-1,kind,cols,True,cost,start)
 if fam==3:bounds[1]=(0.,0.)
 best=[]
 for i in range(starts):
  a=start.copy()
  if k==1 or fam==2:
   a[0]=[4.2,0.,2.8,5.][i]
   a[1]=[50.,.0,2.,120.][i]
  else:
   a[0]=[-1.3,-.7,-.5,-1.8][i]
   a[1]=[.1,.0,.25,.05][i]
  if k==2:
   a[cols]=[6.6,5.3,6.6,7.6][i] if fam!=2 else 0.
   a[cols+1]=[85.,.0,20.,140.][i]
   a[2*cols]=[-2.,-3.5,-.3,-1.][i]
  if cols>=4:
   a[3]=[.2,.1,.5,.4][i]
   if k==2:a[cols+3]=.35
  if cols>=5:
   a[4]=[.6,.9,.25,.25][i]
   if k==2:a[cols+4]=.6
  a[-1]=[-2.,-1.,-3.,-1.5][i]
  if kind==1:a[-2]=[.5,1.5,-1.5,2.][i]
  if kind==3:a[-2]=[-.6,-1.9,.25,.5][i]
  res=minimize(f,a,method='L-BFGS-B',jac=True,bounds=bounds,options={'ftol':1.e-10,'maxiter':iters})
  if np.isfinite(res.fun):best.append(res)
 fit=min(best,key=lambda r:r.fun)
 b=dict(kind=kind,fam=fam,double=k-1,cols=cols,a=fit.x.tolist(),cost=float(fit.fun))
 raw=kernel(x,b);rho=allocate_weighted(raw,C,H,np.exp(fit.x[-1]))
 assert abs(rho@C-H)<1.e-5, (rho@C,H)
 b['loss']=float(E@(1./rho-1.))
 return b
def inclusion(z,w,peak,m,s,n,law,C=None):
 x=covars(z,w,peak,m,s,law['cols']-1)
 keep=protect(z,w,peak)
 if C is None:
  score=kernel(x,law)
  score=np.maximum(score,1.e-36*max(score[~keep].max() if not keep.all() else score.max(),1.e-63))
  pi=np.ones(len(w))
  if keep.sum()>=n:
   keep=np.zeros_like(keep)
  pi[~keep]=allocation(score[~keep],n-keep.sum(),np.exp(law['a'][-1]))
  return pi
 score=kernel(x[~keep],law)
 h=C.sum()*n-C[keep].sum()
 pi=np.ones(len(w))
 pi[~keep]=allocate_weighted(score,C[~keep],h,np.exp(law['a'][-1]))
 assert abs(pi@C-C.sum()*n)<1.e-6
 return pi
def eval_45(t,frac,lam,law):
 z,w,peak,m,s,Q,B,A,L,Y=t
 p=inclusion(z,w,peak,m,s,frac,law,Q)
 return scores(t,lam,p)
def scores(t,lam,p):
 z,w,peak,m,s,Q,B,A,L,Y=t
 squared=Q[:,None]*(w/nom)**2
 v=squared.T@((Y*(1.-Y)+(Y-A-lam*L)**2)*(1./p-1.))/Q.sum()
 T=(w*(Y-lam*L)[:,None]-B)/nom
 base=np.average((T-np.average(T,0,weights=Q))**2,0,weights=Q)
 return np.array([np.sqrt(v.mean()),np.sqrt((base+v).mean()),*np.sqrt(base+v)])
@lru_cache(None)
def cache(k):return extract(k)
@lru_cache(None)
def make(frac,lam,num,k):
 return scaleinfo(1.,frac,lam,num,k=k)
def trial(key):
 frac,lam,num,k,fam,kind,starts=key
 x,C,E,H=make(frac,lam,num,k);t=time.perf_counter()
 model=param(x,C,E,H,fam,kind,starts)
 model.update(frac=frac,lam=lam,num=num,k=k,bins=len(C),elapsed=round(time.perf_counter()-t,2))
 for key,k in [('proxy',0),('actual',1)]:model[key]=eval_45(cache(k),frac,lam,model).tolist()
 return model
