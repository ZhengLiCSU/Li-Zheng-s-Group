"""A variable coarse set for the two-resolution estimator. The rule assigning
amplitude nodes depends only on the angular predictions obtained by both methods."""
from osc_pilot29 import *
def knots29(v,q,m):return guides29(centers29(v,q,0),m,.26,.8)
def field29(v,y,q,G):
 p=projection29(y,G)
 pred=np.exp(v[:,:3]);aux=.88*p+.12*pred
 # Include amplitude and measured peak; use a relative transform at each threshold.
 feat=np.c_[v,np.log(q),G,y,np.log(p+.002),np.arcsinh((p-pred)/(pred+.05)),np.diff(y,axis=1)/np.diff(G,axis=1)]
 norm=np.sqrt(np.mean((aux/ref0)**2,axis=1))+.035
 return feat,aux,norm
@lru_cache(None)
def trained29(key):
 with np.load(D29/f'coarse_{key}.npz')as f:return dict(f)
def predict29(v,y,q,G):
 b=trained29(y.shape[1])
 feat,base,norm=field29(v,y,q,G)
 score=forecast(b,np.clip(feat,b['loc']-12.*b['sd'],b['loc']+12.*b['sd']))
 mu=base+score[:,:3]*norm[:,None]*ref0
 dev=np.exp(np.clip(score[:,3],-6.,2.5))*norm/q
 return mu/q[:,None],dev
