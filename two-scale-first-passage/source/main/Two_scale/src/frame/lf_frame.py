"""On-demand frame trial. Exactly N base draws and N LF + network predictions, no larger screening stage.
Input importance weights remain those of the physical four-observable excursion mixture."""
from system_deploy import *
from guard_bank import read_alt
import guard_bank
from scipy.special import ndtr,stdtr
from w6_evaluate import phases,moments
from pathlib import Path
from design import calibration
W10=D/'W10'

def bankdev(j):
 z,w,v,L,F,y=readsource('archive',j)
 with np.load(W10/f'dev{j:02}.npz')as b:
  I=b['ids'];w=w/b['adjust'][:,None]
  for a,k in zip([z,w,L,F,y],['z','w','L','F','y']):a[I]=b[k]
  for k in v:v[k][I]=b[k]
  U={k:b['upper_'+k]for k in v}
 return (z,w,v,L,F,y),U

def initialize_nn(z,w,F,h,read,guard=True):
 ln=np.log(F[:,:,0]);sig=scales(z)
 pre=guardHF(z,h) if guard else np.array([],int)
 u=np.linalg.norm(w/nom,axis=1)
 p=union(ln,sig)
 priority=u*np.sqrt(np.maximum(p*(1.-p),0.))
 priority[pre]=-1.
 add=np.argsort(-priority,kind='stable')[:max(0,min(6,h-1)-len(pre))]
 sel=np.r_[pre,add]
 obs=np.log(np.array([read(int(i))for i in sel])).reshape(-1,2)
 mu,scale=glm(ln,sig,add,obs[len(pre):],nu=12.)
 return dict(mean=mu,scale=scale,norm=u,pilot=sel,obs=obs,n=len(w))
def choices():
 for f in ['normal','student','exponential','sech','mixture','tied','bilateral','hetero']:
  if f in ['normal','exponential','sech']:
   for s in [.45,.55,.65,.75,.85,.95,1.,1.15,1.3,1.6,2.]:yield f,s,0.,0.
  if f=='student':
   for s in [.4,.6,.8,1.]:
    for df in [3.,5.,8.,12.,18.]:yield f,s,df,0.
  if f=='mixture':
   for s in [.45,.60,.75,.90]:
    for b in [1.,1.25,1.5,2.0]:
     for a in [.03,.10,.20,.35]:yield f,s,b,a
  if f=='tied':
   for s in [.5,.7,.9]:
    for shift in [.45,.95,1.5,2.]:
     for a in [.2,.5,.8]:yield f,s,shift,a
  if f=='bilateral':
   for s in [.55,.75,.95,1.15]:
    for b in [.55,.75,.95,1.15]:yield f,s,b,.0
  if f=='hetero':
   for s in [.55,.75,.95]:
    for b in [.55,.75,.95,1.15,1.35]:yield f,s,b,0.
def probabilities(t,spec):
 f,s,b,a=spec
 if f=='normal':p=ndtr(t/s)
 if f=='student':p=stdtr(b,t/s)
 if f=='exponential':p=.5+.5*np.sign(t)*(-np.expm1(-np.abs(t)/s))
 if f=='sech':p=.5+.5*np.tanh(t/s)
 if f=='mixture':p=(1-a)*ndtr(t/s)+a*ndtr(t/b)
 if f=='tied':p=(1.-a)*ndtr((t-a*b)/s)+a*ndtr((t+(1.-a)*b)/s)
 if f=='bilateral':p=ndtr(np.where(t>0,t/s,t/b))
 if f=='hetero':p=ndtr(t/np.array([s,b]))
 return p[:,0]+(1.-p[:,0])*p[:,1]
def diagnostic(g,h,options,soft,approx=True):
 z,w,v,L,F,y=g;n=len(z);Y=y.max(1)>=1.
 st=initialize_nn(z,w,F,h,lambda i:y[i])
 t=st['mean']/st['scale']
 if soft==0.:c=F[:,:,0].max(1)>=1.
 elif soft<0:c=st['mean'].max(1)>=0.
 else:c=union(st['mean'],st['scale']*soft)
 c=c.astype(float)
 sub=np.ones(n,bool);sub[st['pilot']]=False
 a=np.flatnonzero(sub)
 u=((w/nom)**2).mean(1)
 V=u*(Y-c)**2*(100/n)**2
 ok=(np.abs(t.max(1))<42.)|(V>0.)
 ii=sub&ok
 def res(spec):
  p=probabilities(t[ii],spec)
  score=required(p,c[ii])*np.sqrt(u[ii])
  # identify the nonzero part; omitted far tails remain on the common floor
  a0=h-len(st['pilot'])
  if approx:
   from fc_opt import allocate_weighted
   mass=np.r_[np.ones(ii.sum()),sub.sum()-ii.sum()]
   r=allocate_weighted(np.r_[score,0.],mass,a0,.02)[:-1]
   return V[ii]@(1./r-1.)
  else:
   x=np.zeros(n);x[ii]=score
   pi=finalize(n,st['pilot'],x,h)
   return moments(phaseplan(pi,np.arange(n)),w*((Y-c)/n)[:,None]/nom*100.,pi).mean()
 return np.array([res(q)for q in options])
