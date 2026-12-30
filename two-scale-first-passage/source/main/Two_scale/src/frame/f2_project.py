"""Control for repeated affine entries. Calibration uses only the affine wind model.
Standard-normal coordinates are [6 environment, 32 harmonics]."""
from fd_online import *
from scipy.special import expit
from resolution import fit
from fc_opt import protect,allocate_weighted
from functools import lru_cache
from pathlib import Path
W2=R/'projection'
def dev():
 t=np.load(D/'dev/scope20.npz')
 q=t['joint'];w=t['w']/q[:,None]
 v={k:t[k]for k in ('peak','hit')}
 rows=[]
 for j in range(20):
  with np.load(D/f'dev/stat{j}.npz')as v0:rows.append({k:v0[k]for k in ['peak','time','sign','obs','exp']})
 v.update({k:np.concatenate([r[k] for r in rows])for k in rows[0]})
 np.testing.assert_allclose(t['peak'],v['peak'])
 np.testing.assert_allclose(v['obs'].sum(1),t['m'])
 np.testing.assert_allclose(v['exp'].sum(1),t['s'])
 return t['z'],w,v,t['line'],q
def guard(v):
 k=(v['peak'].max(1)>=1.)
 raw=v['obs'].sum(1)
 return k,raw
def xvar(z,v,kind):
 a=v['peak'];t=v['time'];g=v['sign'];x=v['obs'];s=v['exp']
 h=(a[:,0]<a[:,1]).astype(int)
 i=np.arange(len(h))
 U=np.log(s.sum(1).clip(1e-9))
 m=x.sum(1)
 X=np.column_stack([U,m,a[i,h],a[:,1]/a[:,0].clip(1e-8),z[:,0],t[i,h]/400.,g[i,h]])
 if kind==0:return X[:,:3]
 if kind>1: X=np.c_[X,z[:,1:6],x,np.log(s.clip(1e-9)),t/400.,g]
 if kind>2: X=np.c_[X,z[:,6:]]
 return X
def mk(x,n):
 from sklearn.ensemble import HistGradientBoostingRegressor
 return HistGradientBoostingRegressor(max_iter=n,learning_rate=.075,max_leaf_nodes=15,min_samples_leaf=125,l2_regularization=.06,early_stopping=False,random_state=8115)
def make_prediction(target,X,n,train,sel,wt):
 m=mk(X,n)
 m.fit(X[train],target[train],sample_weight=wt[train]/np.mean(wt[train]))
 return m.predict(X[sel]),m
def components(z,w,v,L,q,K,train,test,n=100,wtmode=1):
 a,m=guard(v)
 x=xvar(z,v,K);Wt=q*np.linalg.norm(w/nom,axis=1)**2
 c=(a.astype(float)-L)/(np.maximum(1,m))
 valid=(m>0.)&a
 weight=Wt*np.maximum(m,1.)**2 if wtmode else np.ones_like(q)
 lam=c.copy()
 lam[~valid]=0.
 R=valid&train
 sel=test&valid
 raw,mdl=make_prediction(c,x,n,R,sel,weight)
 lam[sel]=raw.clip(0.,1.)
 return a.astype(float)-lam*m,mdl
