"""Change-of-measure development scores, conditional angular coverage.
Density, conditional energy and tail magnitudes evaluated on a development archive only."""
from dual_trigger import *
from fd_data import readsource
from f2_proxy import features
from scipy.optimize import minimize
from scipy.linalg import solve
def bank7(j):
 ds=[]
 for i in (j*2,j*2+1):
  with np.load(S7/f'dev{i:02d}.npz') as s:ds.append(dict(s))
 return {k:np.concatenate([d[k]for d in ds])for k in ds[0]}
def quantities(j):
 z,w,v,L,F,y=readsource('archive',j)
 b=bank7(j);w=w/nom
 outer=b['outer_weight']
 # g(u) times the residual-normalizing factor of the old direct proposal
 a=choose_wide(v,b,1.)
 den=.95*.94*outer*(b['hit']-v['hit'])
 d0=(v['peak'].max(1)>=1.)
 du=b['peak'].max(1)>=1.
 ev=y.max(1)>=1.
 m,s=resolution(z,v);p=union(m,.8*s)
 y0=p+(1.-p)*ndtr(np.log(b['peak'].max(1))/.00045)
 B=features(model(8192,0,False)[0],z,w*nom,v)@model(8192,0,False)[1]
 J=(w*L[:,None])@model(8192,0,False)[2]
 err=w*ev[:,None]-B-J
 # E_q[O_k-ES_k hit] = 0 when multiplied by w. Arm-normalized weights are not applied yet.
 U=b['obs'].sum(1)-b['exp'].sum(1)*v['hit']
 U2=b['obs'][:,[0,2]].sum(1)-b['exp'][:,[0,2]].sum(1)*v['hit']
 # Ratios that correspond to zero-mean changes in density whenever multiplied by a function of the six variables.
 score=(w*U[:,None]);u=w*U2[:,None]
 Q=w*d0[:,None]-B-J
 R=w*(ev*1.-d0)[:,None]
 k=1.*(z[:,0]>7.)
 return dict(a=a,den=den,observed=err,true=w*ev[:,None],numeric=Q+w*(y0-d0)[:,None],approx=w*y0[:,None],w=w,miss=du&~d0,goal=ev,ratio=score,ratio29=u,upper=du,lower=d0,k=k,up=b['hit'],lp=v['hit'])
def load(n):
 items=[quantities(j)for j in range(n)]
 return {k:np.concatenate([x[k] for x in items])for k in items[0]}
def calc(target):
 a=target['a'];s=target['den']
 y=target['goal'];U=target['upper'];L0=target['lower']
 alt=U&~L0
 print('tot',len(a),'upper count',U.sum(),'upper only',alt.sum(),'true',y[alt].sum(),'missed original',sum(y&~L0),'missed both',sum(y&~U&~L0),'mean',np.round(a.mean(),6),flush=True)
 def score(X,q):
  # centered by a mean-one density anchor (observed minus estimated mean under the old proposal)
  e=X-X.mean(axis=0)
  return np.sqrt(1./M*np.mean(e**2/q[:,None]))*100
 for alpha in [0.,.025,.05,.1,.2,.3,.5,.7,1.,1.5,2.,4.,10.]:
  t=np.minimum(.75,alpha*a/(1.-a+alpha*a));q=1.+s*t
  assert q.min()>0.
  summary=[score(target[k],q) for k in ['observed','numeric','true','approx']]
  print('coefficient',alpha,'count in 16384',round(M*t.mean(),2),'largest factor',round(q.max(),1),'mass',np.round([q.mean(),q.min()],6),'sd',np.round(summary,6),flush=True)
 if alt.any():
  for key in ['ratio','ratio29']:
   x=target[key]
   risk=target['observed']-target['observed'].mean(0)
   beta=np.linalg.lstsq(x,risk,rcond=1.e-6)[0]
   print(key,np.round(beta,4),'w',np.round([score(risk-x*i,np.ones(len(a)))for i in [.1,.3,.5,.75,1.]],5))
