"""Two resolutions in physical forcing amplitude. The training targets use no 5120-step data.
Approximate signals can have disjoint crossing intervals along the same direction."""
from osc_predict22 import *
D23=X/'D23'
def compactmap(z,tag='fast'):
 b,u=fields(get(tag),angular(z))
 return np.c_[np.log(b),u,z[:,:2]]

def read23(seed,a,b):
 batches=[]
 for j in range(a,b):
  with np.load(D23/f'map_{seed}_{j:03}.npz')as f:batches.append({k:f[k]for k in f.files})
 return {k:np.concatenate([b[k] for b in batches])for k in batches[0]}
def field23(v,y,q,ix):
 # Control scale uses only inputs, angular projection and measured LF knots.
 pred=np.exp(v[:,:3])
 if len(ix):
  proj=angular_proj(y,ix)
  p0=np.maximum(proj,0.)
  aux=.85*p0+.15*pred
  feat=np.column_stack([v,np.log(q),y,np.log(p0+.002),np.arcsinh((p0-pred)/(pred+.05))])
 else:
  aux=pred;feat=np.column_stack([v,np.log(q)])
 norm=np.sqrt(np.mean((aux/ref0)**2,axis=1))+.035
 return feat,aux,norm
def angular_proj(y,ix):
 t=KNOTS[ix]
 v=y
 if ix[0]!=0:
  v=np.c_[v[:,0]-.45*(t[0]-KNOTS[0]),v]
  t=np.r_[KNOTS[0],t]
 if ix[-1]!=64:
  v=np.c_[v,v[:,-1]+.45*(KNOTS[-1]-t[-1])]
  t=np.r_[t,KNOTS[-1]]
 return polar_ctrl(v,t,np.ones(len(v)),mid)
@lru_cache(None)
def cfg(key):
 with np.load(D23/f'model_{key}.npz')as f:return {k:f[k]for k in f}
def evaluate23(key,v,y,q):
 b=cfg(key)
 x,base,norm=field23(v,y,q,b['ix'])
 score=forecast(b,np.clip(x,b['loc']-12.*b['sd'],b['loc']+12.*b['sd']))
 mu=base+score[:,:3]*norm[:,None]*ref0
 dev=np.exp(np.clip(score[:,3],-6.,2.5))*norm/q
 return mu/q[:,None],dev
