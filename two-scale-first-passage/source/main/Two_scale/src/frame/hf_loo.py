"""Single and two-component conditional error laws from the same calibration observations.
No information from the hold-out bank is read."""
from joint_frame import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.linalg import solve
from itertools import product
def train_err(k):
 z,v,y=get_fit()
 cen,sd,b,sigma=profile(1)[k]
 a=v['peak'][:,1-k]
 sel=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 x=((make(z,v,k,1)-cen)/sd)[sel]
 y0=np.log(y[sel,k]/a[sel])
 w=np.exp(-.5*(np.log(a[sel])/.25)**2).clip(.025,1.)
 w*=np.where(a[sel]>=v['peak'][sel,k],1.,.25)
 w/=w.mean()
 R=solve(x.T@(w[:,None]*x)+np.diag([1.e-3]+[1.]*(x.shape[1]-1)),x.T*w,assume_a='pos')
 np.testing.assert_allclose(R@y0,b)
 e=(y0-x@b)/sigma/(1.-np.sum(R.T*x,axis=1))
 np.testing.assert_allclose((w@e**2)/w.sum(),1.)
 return e,w
def estimate(k):
 e,w=train_err(k)
 def risk(u):
  a,b,p=u
  density=(1.-p)*np.exp(-.5*(e/a)**2)/a+p*np.exp(-.5*(e/b)**2)/b
  return -(w@np.log(density+1.e-90))/w.sum()
 best=min([minimize(risk,[a,b,p],bounds=[(.2,1.),(1.,5.),(.01,.8)],method='L-BFGS-B')for a,b,p in product([.55,.85],[1.1,2.],[.10,.3])],key=lambda r:r.fun)
 return np.array(best.x)
@lru_cache(None)
def parameters():
 return np.column_stack([estimate(k) for k in [0,1]])
def event(shift,scale,a,b,p):
 t=shift/scale
 cond=ndtr(t/a)*(1.-p)+ndtr(t/b)*p
 return cond[:,0]+(1.-cond[:,0])*cond[:,1]
def methods():
 return ['One','Two_ML','Two_tail','One_1.15','Two_near','One_0.85']
def select_h(state,h,aux=None):
 m=state['mean'];s=state['scale'];norm=state['norm'];n=state['n']
 c=union(m,.7*s)
 choices=[union(m,s),event(m,s,*parameters()),event(m,s,.90,1.8,.03),
          union(m,1.15*s),event(m,s,.75,1.25,.33),union(m,.85*s)]
 if aux is not None:choices=[choices[k]for k in aux]
 for p in choices:
  pi=finalize(n,state['pilot'],norm*required(p,c),h)
  yield c,pi
