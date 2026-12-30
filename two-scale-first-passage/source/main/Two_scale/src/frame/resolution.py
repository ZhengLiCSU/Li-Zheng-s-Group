"""Uncertainty at two resolutions of the same physical first-passage event."""
from design import *
def regfeatures(z,a,sign,keys):
 # a in drift-roof order, signed direction of each local peak, time in sample fractions
 return np.column_stack([np.ones(len(z)),z[:,0]-4,z[:,3],z[:,4],z[:,2],sign,np.log(np.maximum(a,1e-3)),keys])
@lru_cache(None)
def fit(method='median'):
 t=np.load(D/'train_channels.npz')
 a=t['peak'][:,::-1]
 y=t['true'][:,:2][:,::-1]
 z=t['z']
 err=np.log(y/a)
 # Model for fifth-floor drift and roof only, not for the global system peak.
 b=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 c=err[b]
 if method=='median':
  center=np.median(c,0)
  return center,1.4826*np.median(abs(c-center),0)
 if method=='linear':
  fits=[]
  for k in (0,1):
   V=regfeatures(z,a[:,k],t['sign'][:,1-k],t['time'][:,1-k]/400.)[b]
   base=V.mean(0);sd=V.std(0);base[0]=0.;sd[0]=1.
   X=(V-base)/sd
   B=np.linalg.inv(X.T@X+np.diag([.01]+[10.]*(V.shape[1]-1)))
   beta=B@X.T@c[:,k]
   errloo=(c[:,k]-X@beta)/(1.-np.sum((X@B)*X,1))
   fits.append((base,sd,beta,np.mean(errloo**2)**.5))
  return fits
 raise KeyError(method)
def localized(z,a,f,v,method='median'):
 use=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 b=np.c_[((f[:,0,1]==4)| (abs(np.log(a.max(1)))>=.03)) & use,use]
 T=v['peak'][:,::-1]
 if method=='median':
  m,s=fit(method);m=np.log(T)+m;s=np.broadcast_to(s,m.shape)
 else:
  m=np.log(T);s=np.empty_like(m)
  for k,(cen,sd,beta,sigma) in enumerate(fit(method)):
   B=regfeatures(z,T[:,k],v['sign'][:,1-k],v['time'][:,1-k]/400.)
   m[:,k]+=((B-cen)/sd)@beta
   s[:,k]=sigma
 # A physical branch can only overrule an unresolved floor within its own validity band.
 wide=scales(z)
 valid=b&(abs(m-np.log(a))<np.maximum(5.*wide,.012))
 return np.where(valid,m,np.log(a)),np.where(valid,s,wide),valid
