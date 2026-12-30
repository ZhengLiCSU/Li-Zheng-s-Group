"""Projection of conditional harmonic and environmental errors.
Shared feature budget, same angular and harmonic information, same time integrator.
The contrast is the allocation of a fixed number of controls between two levels of the
conditioning sigma-fields. No HF response from a validation group enters the fit.
"""
from frame_cov17 import *
from scipy.linalg import solve as symsolve
from assessment import moments
W18=D/'W18'
DB=267
G=384
PARTS=[('Unextended',0,0),('Environment',G,0),('Harmonics',0,G),('Joint',192,192),
       ('CompactBoth',7,3),('CompactG',7,0),('CompactH',0,3),('FullBoth',384,384),
       ('MoreEnvironment',288,96),('MoreHarmonics',96,288)]
def columns(lim1,lim2):
 a=np.r_[np.arange(DB+lim1),np.arange(DB+G,DB+G+lim2)]
 return a.astype(int)
def field_columns(z,mods):
 # Each bounded hidden function has an elementary mean under every component of g.
 p,m,c=mixture();res=[];means=[];outs=[];const=[]
 for model in mods:
  w=model['W'];b=model['b']
  x=z[:,:6]@w+b
  u=m@w+b;v=np.einsum('bid,id->bd',c@w,w)
  if str(model['activation'])=='cos':
   F=np.cos(x);Q=np.cos(u)*np.exp(-.5*v)
  elif str(model['activation'])=='gauss':
   F=np.exp(-.5*x*x);Q=np.exp(-.5*u*u/(1.+v))/np.sqrt(1.+v)
  else:raise KeyError('field')
  mu=p@Q
  y=F@model['A']+model['a']
  r=mu@model['A']+model['a']
  # Sorting involves previously fitted output weights only.
  order=np.argsort(-np.sum(model['A']**2,axis=1),kind='stable')
  outs.append(y);const.append(r)
  res.append(F[:,order]);means.append(mu[order])
 arr=np.stack(res,axis=2).reshape(len(z),-1);avg=np.stack(means,axis=1).ravel()
 return np.column_stack([np.ones(len(z))]+outs+[arr]),np.concatenate([np.ones(1)]+const+[avg])
def columns18(z,w,v,traces,models,R=16,common=False):
 B=spatial_basis(one_matrix(z,w,v),2,1)
 assert B.shape[1]==DB-3
 if common:return B
 F,E=field_columns(z,models)
 base=outer_scale(z,w,v)
 coarse=base[:,None]*F[:,:G]-E[:G]
 count=v['obs'].sum(1)
 raw=count*(traces[:,0]-traces[:,1:R+1].mean(1))
 # The factor multiplying the signed difference is deterministic for a given
 # environment after cancelling the full joint likelihood.
 W=w/nom
 H=W*raw[:,None]
 local=np.c_[H,np.linalg.norm(H,axis=1)[:,None]*np.sign(raw[:,None])*F[:,1:G-2]/np.sqrt(3.)]
 X=np.c_[B,coarse,local]
 assert X.shape[1]==DB-3+2*G and np.isfinite(X).all()
 return X

def gram0(source,R,a,b,measure=False):
 pre=0.;K=0.
 for j in range(a,b):
  with np.load(W18/f'{source}_{R}_G_{j:03d}.npz')as f:
   pre=pre+f['label'if measure else'gram']
   K=K+f['pen']
 cnt=float(pre[0,0]);A=pre[1:,1:]/cnt-np.outer(pre[1:,0],pre[1:,0])/cnt**2
 return A,K/cnt
def evalfit(W,train,charge,eta,idx):
 x,y=train
 score,lev=W
 C=x[3:,3:][np.ix_(idx,idx)].copy()
 C[:3,:3]+=charge
 cross=x[3:,:3][idx]
 # Regularized linear projection. No fitted intercept is carried into deployment.
 reg=np.maximum(.005,np.diag(C))
 reg[:DB]=1.
 C.flat[::len(C)+1]+=eta*reg
 B=symsolve(C,cross,assume_a='pos')
 v=score[3:,3:][np.ix_(idx,idx)]
 cost=np.diag(score[:3,:3])+np.sum(B*(v@B-2.*score[3:,:3][idx]),0)+np.sum(B[:3]*(lev@B[:3]),0)
 return B,cost
def fit(R):
 tr=gram0('study',R,0,16)
 va,ev=gram0('study',R,16,20)
 full=gram0('study',R,0,20)
 names=[];b0=[];lambdas=[];scores=[]
 for name,n1,n2 in PARTS:
  idx=columns(n1,n2)
  choices=[]
  for eta in [.000001,.00001,.0001,.001,.003,.01]:
   b,err=evalfit((va,ev.mean(0)),tr,tr[1].mean(0),eta,idx)
   choices.append((np.mean(err),eta))
  r,eta=min(choices)
  beta=np.zeros((6,DB+2*G,3))
  for k in range(6):
   beta[k,idx]=evalfit((full[0],full[1][k]),full,full[1][k],eta,idx)[0]
  names.append(name);b0.append(beta);lambdas.append(eta);scores.append(r)
  print(name,eta,round(100*np.sqrt(r/M),6),flush=True)
 save(W18/f'fit_{R}.npz',arms=names,coef=np.stack(b0),ridge=lambdas,objective=scores,nrep=R)
