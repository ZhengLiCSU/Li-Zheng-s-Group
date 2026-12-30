"""Projection onto pre-selection information. The trees never use nonlinear responses."""
from f2_project import *
from resolution import regfeatures
from numba import njit
from wind_width import whiten,cell
from scipy.linalg import solve
def prob0(z,v,mode='linear'):
 a=v['peak'][:,::-1]
 m=np.log(a)
 if mode=='median':
  center,sd=fit('median')
  m=m+center
 else:
  sd=[]
  for k,(center,d,b,s) in enumerate(fit('linear')):
   r=regfeatures(z,a[:,k],v['sign'][:,1-k],v['time'][:,1-k]/400.)
   m[:,k]+=(r-center)/d@b
   sd.append(s)
  sd=np.array(sd)
 u=union(m,sd)
 return u,m,sd
def save_forest(m,f):
 names=['feature_idx','num_threshold','left','right','is_leaf','value']
 arrays=[np.column_stack([u[0].nodes[k]for k in names])for u in m._predictors]
 d=np.zeros((len(arrays),max(len(t)for t in arrays),len(names)))
 for ix,t in enumerate(arrays):d[ix,:len(t)]=t
 save(f,forest=d,base=m._baseline_prediction.ravel()[0])
@njit(cache=True)
def rt(x,trees,init):
 out=np.empty(len(x))
 for i in range(len(x)):
  v=init
  for k in range(trees.shape[0]):
   r=0
   while trees[k,r,4]==0.:
    cut=trees[k,r,1]
    r=int(trees[k,r,2] if x[i,int(trees[k,r,0])]<=cut else trees[k,r,3])
   v+=trees[k,r,5]
  out[i]=v
 return out
@lru_cache(None)
def load_model(index):
 with np.load(W2/f'forest{index}.npz')as f:return f['forest'],float(f['base'])
def jhat(z,v,index=2):
 x=xvar(z,v,2);a,m=guard(v)
 U=rt(x,*load_model(index))
 return a.astype(float)-m*U.clip(0.,1.)
def train():
 z,w,v,L,q=dev()
 ids=np.arange(len(q))//8192
 pred=L.copy()
 for index in (0,1,2):
  train=(ids%2!=index)
  test=~train if index<2 else np.ones_like(train)
  hat,mdl=components(z,w,v,L,q,2,train,test,n=118,wtmode=1)
  save_forest(mdl,W2/f'forest{index}.npz')
  rebuild=jhat(z,v,index)
  err=abs(hat[test]-rebuild[test]).max()
  assert err<1e-10,err
  if index<2:pred[test]=hat[test]
  print('trained',index,'prediction rms',np.sqrt(q[test]@((hat[test]-L[test])**2)/q[test].sum()),flush=True)
 save(W2/'oof.npz',jhat=pred,p_med=prob0(z,v,'median')[0],p_lin=prob0(z,v)[0])
def features(model,z,w,v):
 wids=model['widths'];basis=model['basis']
 kernel=[[wids[h]for h in row] for row in model['kernel']]
 o,t,u=whiten(z,w,v['hit']);out=[]
 for i in range(12):
  r=(o[:,i:i+1],t[:,i:i+1],u[:,i:i+1,:])
  for width,offset in kernel[i%len(kernel)]:out.append(cell(*r,width,offset,basis)[:,0,:])
 return np.column_stack(out)
def cal_data():
 z,w,v,L,q=dev()
 with np.load(W2/'oof.npz')as f:jh=f['jhat']
 return z,w,v,L,q,jh
def workspace(n,z,w,v,L,q,jh,p,weights,idx):
 model=bank()[n,1,4]['model'];B=features(model,z[idx],w[idx],{k:x[idx]for k,x in v.items()})
 norm=w[idx]/nom
 g=L[idx];hg=jh[idx];q=q[idx]/q[idx].sum()
 J=norm*g[:,None];Jr=norm*(g-hg)[:,None]
 X=np.column_stack([J,B]);Y=norm*p[idx,None]
 # Conditional expectation of the binary response under the fitted local error distribution.
 Xc=X-q@X;Yc=Y-q@Y
 cov=Xc.T@(Xc*q[:,None]);xy=Xc.T@(Yc*q[:,None])
 M0=np.sum(Yc**2*q[:,None],0)+q@(norm**2*(p[idx]*(1.-p[idx]))[:,None])
 return model,cov,xy,M0,Jr,weights[idx]*0.+q
