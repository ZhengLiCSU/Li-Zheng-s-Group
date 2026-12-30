"""Caching for independent replay. Cache generation never changes a candidate rule."""
from fd_online import *
from condlaw import exchange
from concurrent.futures import ProcessPoolExecutor,as_completed
folder=R/'fresh'
def fresh(j):
 p=folder/f'f{j:04}.npz'
 with np.load(p)as t:
  assert t['j']==j
  return t['z'],t['w'],{k:t[k] for k in vkeys},t['L'],t['F'],t['y']
vkeys=['peak','time','sign','hit','obs','exp']
def old(j):
 with np.load(D/'archive'/'joint'/f'in{j}.npz')as t:
  z=t['z'];w=t['w'];v={k:t[k]for k in vkeys}
 with np.load(D/'archive'/'joint'/f'aux{j}.npz')as s:L=s['line'].mean(1)
 with np.load(D/'archive'/'four'/f'joined{j}.npz')as d:y=d['y'][0];f=d['features'][0]
 return z,w,v,L,f,y
def readsource(name,j):
 def flat(a,b):return np.concatenate([a,b],axis=0)
 assert name in ('archive','joint')
 a,b=[(old if name=='archive' else fresh)(i) for i in (j*2,2*j+1)]
 data=[{k:flat(x[k],y[k])for k in x} if isinstance(x,dict)else flat(x,y)for x,y in zip(a,b)]
 assert data[0].shape==(M,38)and data[1].shape==(M,3)and data[-1].shape==(M,2)and data[-2].shape==(M,2,11)
 return data
def prepare():
 global net
 net=FineNet(100)
def task(j):
 path=folder/f'f{j:04}.npz'
 if path.exists():return j,0.
 T=[];t=time.perf_counter()
 for ix in range(j*16,j*16+16):
  with np.load(D/'independent_joint_reference'/f'raw{ix:04}.npz') as q:
   assert q['index']==ix and list(q['seed'])==[418787399,64127,2199,ix]
   T.append((q['z'],q['w'],q['y']))
 z,w,y=map(np.concatenate,zip(*T))
 assert np.isfinite(w).all()and np.isfinite(y).all()
 v=exchange(z)
 l=slices(z,2).mean(1)
 f=np.array([signals(*net.both(a))for a in z])
 assert np.isfinite(f).all() and (f[:,:,0]>0.).all()
 sec=time.perf_counter()-t
 save(path,z=z,w=w,y=y,F=f,L=l,**v,j=j,elapsed=sec)
 return j,sec
