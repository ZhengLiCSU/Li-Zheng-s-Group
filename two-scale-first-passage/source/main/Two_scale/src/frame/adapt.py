"""Sequential certainty pilot and unequal-probability fixed-budget correction on the unresolved set."""
from design import *
def forecast(m,s,shape='gauss'):
 t=m/s
 if shape=='gauss':p=ndtr(t)
 elif shape=='mix':p=.97*ndtr(t)+.03*ndtr(t/1.8)
 elif shape=='six':p=.98*ndtr(t)+.02*stdtr(6,t)
 elif shape=='student':p=stdtr(8,t)
 elif shape=='clip':p=.94*ndtr(t)+.06*ndtr(t/1.5)
 else:raise KeyError(shape)
 return p[:,0]+(1.-p[:,0])*p[:,1]
def choose(pi,score,n):
 # Order by remaining posterior score even if several candidates have unit inclusion weight.
 return np.argsort(-score,kind='stable')[:n]

def q_from(m,s,wt,shape):
 p=forecast(m,s,shape)
 r=wt*np.sqrt(np.maximum(p*(1.-p),0))
 return p,r
def glm(mu,sig,idx,logtruth,nu=8.):
 # Positive pseudocount shrinkage. Uses neither weights nor labels for unselected points.
 if len(idx)==0:return mu,sig
 t=(logtruth-mu[idx])/sig[idx]
 t=np.clip(t,-4.,4.)
 center=t.sum(0)/(nu+len(idx))
 scale=np.sqrt((nu+np.square(t-center).sum(0)+nu*center**2)/(nu+len(idx)))
 return mu+sig*center,sig*scale
def grouped(z,mu,sig,idx,logtruth,nu=6.,gates=None):
 if len(idx)==0:return mu,sig
 t=(logtruth-mu[idx])/sig[idx]
 t=np.clip(t,-4.,4.)
 gate=mu.argmax(1)
 if gates is None:gates=np.zeros(len(z))
 avg=np.zeros_like(mu);scale=np.ones_like(mu)
 for k in (0,1):
  for tag in np.unique(gates):
   use=(gates==tag)
   hit=use[idx]&(gate[idx]==k)
   if not hit.any():continue
   v=t[hit,k]
   center=v.sum()/(nu+len(v))
   sd=np.sqrt((nu+np.square(v-center).sum()+nu*center**2)/(nu+len(v)))
   avg[use,k]=center
   scale[use,k]=sd
 return mu+sig*avg,sig*scale
def width(z,a,name,supplied=None):
 if name=='dual':return scales(z)
 if name=='lead':
  s=scales(z)
  return np.repeat(s[np.arange(len(a)),a.argmax(1)][:,None],2,axis=1)
 if name=='plain':return np.tile([calibration()[-2],calibration()[-3]],(len(a),1))
 if name=='knn':
  sx=np.full(len(a),.001)
  j=abs(np.log(a.max(1)))<.03
  sx[j]=scale_nn(z[j],a[j])
  return np.repeat(sx[:,None],2,axis=1)
 if name=='narrow':return np.full_like(a,calibration()[-3])
 if name=='wide':return np.full_like(a,calibration()[-2])
 if name[0]=='S':return np.full_like(a,float(name[1:])*.001)
 if name=='custom':return supplied
 raise ValueError(name)
def pilot(z,w,a,h,mode='dual',shape='mix',n0=6,guard=.03,boost=1.,update='glm',signed=None,nu=8.,custom=None,wt=None):
 # Calibration and certainty decisions precede observation of the pilot responses.
 if wt is None:wt=mass(w,a)
 m=np.log(a)
 s=width(z,a,mode,custom)*boost
 out=outside(z,h)
 p,r=q_from(m,s,wt,shape)
 risk=r.copy();risk[out]=-1.
 add=max(min(n0-len(out),h-1-len(out)),0)
 cert=np.r_[out,choose(None,risk,add)].astype(int)
 def post(logtruth):
  known=np.ones(len(z),bool);known[cert]=False
  keep=known
  idx=cert[len(out):]
  b=logtruth[len(out):]
  if update=='none' or not len(idx):mu,sd=m,s
  elif update=='glm':mu,sd=glm(m,s,idx,b,nu)
  elif update=='group':mu,sd=grouped(z,m,s,idx,b,nu)
  elif update=='sign':mu,sd=grouped(z,m,s,idx,b,nu,gates=signed)
  elif update=='shift':
   mu,sd=glm(m,s,idx,b,nu);sd=s
  else:raise KeyError(update)
  pnew,rnew=q_from(mu,sd,wt,shape)
  pi=np.ones(len(z))
  pi[keep]=allocation(rnew[keep],h-len(cert),guard)
  return pnew,pi,rnew
 return cert,post
