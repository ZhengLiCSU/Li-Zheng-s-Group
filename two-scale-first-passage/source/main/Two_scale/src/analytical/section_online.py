"""Production computation. The solver callback receives exactly h coordinates in each calculation.
The auxiliary is integrated on its own grid; it carries no reference probabilities or HF contour data.
"""
from section_model import *
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
SETTINGS=[(n,h)for n in (2048,4096,8192)for h in (32,64)]
def quotas(h):
 return np.array([[11,10,11],[22,21,21]])[int(h==64)]
def rr(*a):return np.random.default_rng(list(map(int,a)))
def draw_indices(n,m,u,t):
 if t=='systematic':return np.floor((u+np.arange(m))*(n/m)).astype(int)
 elif t=='block':
  h=n//m
  return (np.arange(m)*h + np.floor(u[:m]*h)).astype(int)
 raise KeyError(t)
def evaluate(g,seed,n,h,kind,policy,nref=1,strat=True,solver=peak):
 r=rr(seed,313,n)
 source=(r.random(n)+np.arange(n))/n if strat else r.random(n)
 allx,allw=g.transform(source)
 assert np.isfinite(allx).all()
 calls=[];rec=[]
 def callback(t,k,j):
  v=solver(t)
  if not np.isfinite(v).all():raise ValueError('nonfinite peak')
  calls.append(np.c_[t,v,np.full(len(t),k),np.full(len(t),j)])
  return v
 values=g.a.copy()
 for k,hh in enumerate(quotas(h)):
  pairs=int(nref if np.isscalar(nref)else nref[k]) if kind!='one' else 0
  m=hh-pairs
  assert 0<=pairs<=m
  # All selected profiles are sampled without replacement at this target.
  if strat:i=draw_indices(n,m,rr(seed,341,n,h,k).random(),'systematic')
  else:i=rr(seed,341,n,h,k).choice(n,m,replace=False)
  assert len(set(i))==m and np.all(i<n)
  x=allx[i];w=allw[i];a,s,b=g.evaluate(x,k)
  if kind=='one':
   jj=np.arange(m);c=a;band=s;z0=np.zeros(m)
  else:
   c=refine(x,a,s,b,k,lambda A:callback(A,k,0))
   z0=w*diff(c,a)
   jj=rr(seed,3145,n,h,k).choice(m,pairs,replace=False)
   if kind=='dynamic':band=fine_sd(a,c,s,b)
   elif kind=='common':band=s
   elif kind=='const':band=np.ones_like(s)
   else:raise KeyError(kind)
  scale,degrees=policy[k]
  y,wy=sample(c[jj],band[jj]*scale,rr(seed,349,n,h,k),degrees,rho=cover(x[jj],k))
  F=callback(np.c_[x[jj],y],k,1)>=BOUNDS[k]
  R=F*1.-(y>=c[jj])
  zi=R*wy*w[jj]
  assert len(zi)==(m if not pairs else pairs)
  values[k]+=np.mean(z0)+np.mean(zi)
  meta=np.c_[np.full(m,k),i,x,w,a,s,b,c,z0,np.full(m,-1.),np.zeros(m),np.zeros(m)]
  meta[jj,9:]=np.c_[y,wy,zi];rec.append(meta)
 calls=np.vstack(calls)
 assert calls.shape==(h,5)
 return values,calls,np.vstack(rec)
