"""Study signed discrepancy between the nonlinear frame peaks and the linearized wind channels."""
from fd_data import *
from scipy.linalg import solve
from scipy.special import ndtr,logit,expit
from resolution import fit as tangent
from hashlib import sha256
G=D/'last_diagnostic'/'risk'
def get_fit():
 t=np.load(D/'train_channels.npz')
 return t['z'],{k:t[k]for k in vkeys if k in t.files},t['true'][:,:2][:,::-1]
def hold():
 z,w,v,l,f,y=zip(*(readsource('archive',j) for j in range(20)))
 v={k:np.concatenate([a[k]for a in v])for k in v[0]}
 return np.concatenate(z),np.concatenate(w),v,np.concatenate(f),np.concatenate(y)
def make(z,v,k,kind):
 # z[:,0] and the two mechanical coordinates determine interpolation on the affine grid.
 a=v['peak'][:,1-k]
 s=v['sign'][:,1-k];j=v['time'][:,1-k]
 x=z[:,0];d=z[:,3];y=z[:,4]
 u=d/.5;r=y
 t=2*np.pi;frac=lambda v:np.sin(np.pi*v)**2
 X=[np.ones(len(z)),x-4.,d,y,z[:,2],s,np.log(a),j/400.]
 Z=[x-4.,d,y,z[:,2],z[:,1],np.sin(.32*np.pi*np.tanh(z[:,5])),np.cos(.32*np.pi*np.tanh(z[:,5]))]
 if kind>=1:X.extend([s*a,s*a**2,a**2,np.log(v['peak'][:,k]),z[:,1],z[:,5]])
 if kind>=2:X.extend([s*g for g in Z]+[s*a*g for g in Z])
 if kind>=3:X.extend([frac(u),frac(r),frac(40*x),np.sin(t*u),np.sin(t*r),np.sin(40*t*x)])
 if kind>=4:
  X.extend([np.cos(.015*t*j*.05),np.sin(.015*t*j*.05)])
  X.extend([Z[q]*Z[b]for q in range(len(Z)) for b in range(q+1)])
 return np.column_stack(X)
def fitX(z,v,y,k,kind,ridge,wd,adv):
 X=make(z,v,k,kind);orig=v['peak'][:,1-k]
 useful=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 X=X[useful];err=np.log(y[useful,k]/orig[useful])
 cen=X.mean(0);std=X.std(0);cen[0]=0;std[0]=1.;std[std<1.e-8]=1.
 X=(X-cen)/std
 weight=np.ones(len(X))
 weight*=np.exp(-.5*(np.log(orig[useful])/wd)**2).clip(.025,1.)
 if adv:weight*=np.where(orig[useful]>=v['peak'][useful,k],1.,.25)
 weight/=weight.mean()
 cov=X.T@(weight[:,None]*X)+np.diag([1.e-3]+[ridge]*(X.shape[1]-1))
 R=solve(cov,X.T*weight,assume_a='pos')
 beta=R@err
 loo=(err-X@beta)/(1.-np.sum(R.T*X,1))
 return cen,std,beta,np.sqrt(np.mean(loo**2*weight))
def test():
 z0,v0,y0=get_fit()
 z,w,v,f,y=hold()
 A=v['peak'][:,::-1]
 for k in range(2):
  mask=(abs(np.log(A[:,k]))<.003)&(A[:,k]>=A[:,1-k])& (abs(np.log(y[:,k]/A[:,k]))<.003)
  Z=z[mask];V={m:q[mask] for m,q in v.items()}
  e=np.log(y[mask,k]/A[mask,k])*1.e6
  print('channel',k,'number',len(Z),'raw',np.round(np.percentile(e,[.1,1,5,25,50,75,95,99,99.9]),1),flush=True)
  for s in [-1.,1.]:
   hit=V['sign'][:,1-k]==s
   if np.any(hit):print('sign',s,hit.sum(),np.round(np.percentile(e[hit],[.1,1,5,25,50,75,95,99,99.9]),1))
  for kind in range(5):
   X=make(Z,V,k,kind)
   trial=[]
   for r in [.05,1.,10.,50.]:
    for wd in [99.,.25,.1]:
     for adv in [0,1]:
      cen,std,b,dev=fitX(z0,v0,y0,k,kind,r,wd,adv)
      er=e-(X-cen)/std@b*1.e6
      trial.append([r,wd,adv,dev*1.e6,np.std(er),np.sqrt(np.mean(er**2)),np.median(abs(er)),np.percentile(abs(er),99)])
   print(kind,'opt',np.round(min(trial,key=lambda t:t[5]),2),'loo',np.round(min(trial,key=lambda t:t[3]),2),flush=True)
  stats=np.column_stack([e, e**2])
  for mode in [0,1]:
   feat=make(Z,V,k,4)
   order=np.corrcoef(np.column_stack([stats[:,mode],feat[:,1:]]),rowvar=False)[0,1:]
   j=np.argsort(-np.abs(order))[:7]
   print('mode',mode,'top',j+1, np.round(order[j],2),flush=True)
