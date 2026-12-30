"""Joint constrained allocation for a candidate sample and subsequent event verification.
All calibration for response risk uses the 112 training histories. score_eval is separate."""
from hf_shape_develop import get_fit,make,fitX
from f2_calibration import model,features,jhat,broad,pbar
from fc_opt import protect
from fd_online import *
from design import outside as guardHF,scales
from stage_price import solve_nested
from adapt import glm
@lru_cache(None)
def profile(typ):
 z,v,y=get_fit()
 if typ==0:return [fitX(z,v,y,k,0,10,1.e9,0)for k in range(2)]
 if typ==1:return [fitX(z,v,y,k,1,1.,.25,1)for k in range(2)]
 if typ==2:return [fitX(z,v,y,k,0,.05,.25,1)for k in range(2)]
 raise KeyError(typ)
def resolution(z,v,typ=1):
 t=v['peak'][:,::-1];m=np.log(t);s=np.empty_like(t)
 for k,(cen,sd,b,sigma)in enumerate(profile(typ)):
  m[:,k]+=(make(z,v,k,1 if typ==1 else 0)-cen)/sd@b
  s[:,k]=sigma
 return m,s
def state0(z,w,v,F,m,s,read,h=32,refine=True):
 a=F[:,:,0];ml=np.log(a);sl=scales(z)
 ok=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 valid=(abs(m-ml)<np.maximum(5*sl,.012))&ok[:,None]
 valid[:,0]&=F[:,0,1]==4
 mt=np.where(valid,m,ml);st=np.where(valid,s,sl)
 norm=np.linalg.norm(w/nom,axis=1)
 pre=guardHF(z,h)
 opt=np.ones(len(z),bool);opt[pre]=False
 p=union(mt,st);q=union(ml,sl)
 r=norm*np.sqrt(np.maximum(0,p*(1.-p)+.03*(p-q)**2));r[pre]=-1.
 add=np.argsort(-r,kind='stable')[:max(0,min(6,h-1)-len(pre))]
 idx=np.r_[pre,add].astype(int)
 obs=np.log(np.array([read(int(i))for i in idx])).reshape(-1,2)
 mu,sd=glm(mt,st,add,obs[len(pre):],nu=14. if refine else 8.)
 return dict(mean=mu,scale=sd,pilot=idx,tail=~valid,obs=obs,z=z,v=v,norm=norm,n=len(w))
def required(prob,c):
 return np.sqrt(np.maximum(prob*(1-prob)+(prob-c)**2,0.))

def finalize(n,pilot,raw,h,lower=.02):
 active=np.ones(n,bool);active[pilot]=False
 pi=np.ones(n)
 pi[active]=allocation(raw[active],h-len(pilot),lower)
 assert abs(pi.sum()-h)<2e-8 and pi.min()>0.
 return pi
def environment(z,w,v,n,typ):
 m,s=resolution(z,v,typ)
 J=jhat(z,v);g=broad(z,v)
 md,c,beta=model(n,0,False)
 B=(features(md,z,w,v)@c)*nom
 return dict(m=m,s=s,j=J,g=g,b=beta,B=B)
def prices(z,w,v,d,n,h,centered=True,budget_scale=1.,strength=1.,sd=.75):
 f=protect(z,w,v['peak'])
 a=(v['peak'].max(1)>=1.).astype(float)
 u=w/nom
 p=union(d['m'],sd*d['s'])
 A=np.sum((u@d['b'])**2,1)*(d['g']*strength)
 if not centered:A+=np.sum(u*u,1)*(p-a)**2
 B=np.sum(u*u,1)*p*(1.-p)
 return solve_nested(A,B,n,(h-6)*budget_scale,.01,.02,f)
def selection(z,w,v,n,h,types=(1.,),typ=1):
 d=environment(z,w,v,n,typ)
 for c in types:
  p,r,t=prices(z,w,v,d,n,h,budget_scale=c)
  yield p,r,t
