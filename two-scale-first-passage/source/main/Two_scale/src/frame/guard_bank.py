"""Generate an auxiliary wind proposal with a second region of the structure.
The proposal is unchanged on the shared safety branches. The probability of selecting the
upper-storey trigger depends only on the first six inputs. No result-dependent replacement."""
from guard_proposal import *
from holdout_cache import fresh
from f2_proxy import features
AUX=S7/'guard'
alpha=.50
def original_masks(j):
 sel=[]
 for k in (2*j,2*j+1):
  for ix in range(k*16,k*16+16):
   u=np.random.default_rng([44291735,94733,592723,ix,1]).random(512)
   sel.append(u>=.05+.95*.06)
 return np.concatenate(sel)
def random(j):return np.random.default_rng([3379182,890173,20309,j])
def changed(z,w,v,j,orig=False,check=False):
 def g(z):return ratio(z,read_design(D/'outer_law.npz')[0])
 rg=random(j)
 u=extra(z)
 # mask relies on exactly the same namespace as holdout_frame.py. For development draws explicitly supply fresh flags instead.
 valid=original_masks(j) if orig is False else orig
 f=fraction(v,u,alpha)
 I=np.flatnonzero(valid & (rg.random(len(z))<f))
 wt=g(z)*w[:,0]*np.exp(-z[:,0]*MEANS[0]+.5*MEANS[0]**2)
 adj=gain(v,wt,u,f)
 assert adj.min()>.59
 a=z[I].copy()
 if len(I):
  a[:,6:]=rg.normal(size=(len(a),32));noise=rg.random((len(I),3))
  new=upper(a)
  project(a,*new,bundle(*new,1.),np.ones(len(a),bool),noise)
  t=exchange(a);tu=extra(a)
  gg,base=coverage(a)
  adj_u=base+.95*.94*gg*((1.-f[I])*t['hit']+f[I]*tu['hit'])
  np.testing.assert_allclose(f[I],fraction(t,tu,alpha),rtol=1.e-11,atol=1.e-13)
  W=np.exp(a[:,:1]*MEANS-.5*MEANS**2)/adj_u[:,None]
  assert (tu['obs'].sum(1)>0).all()
  for q in tu:u[q][I]=tu[q]
 else:
  t={k:d[I]for k,d in v.items()};W=w[I].copy()
 if check:
  Z=z.copy();Z[I]=a
  w0=w/adj[:,None];w0[I]=W
  b0,b1=exchange(Z),extra(Z);G,K=coverage(Z)
  f0=fraction(b0,b1,alpha)
  Q=K+.95*.94*G*((1.-f0)*b0['hit']+f0*b1['hit'])
  np.testing.assert_allclose(np.exp(Z[:,:1]*MEANS-.5*MEANS**2)/Q[:,None],w0,rtol=1.e-10)
  for k in b1:np.testing.assert_allclose(b1[k],u[k],rtol=1.e-10,atol=1.e-13)
 return dict(ids=I,z=a,w=W,adjust=adj,prob=f,**t,**{'upper_'+k:val for k,val in u.items()})
def init():
 global frame,net
 frame=Plane();net=FineNet(100)
def task(j):
 path=AUX/f'g{j:03}.npz'
 if path.exists():return j,0.
 from holdout_cache import readsource
 t=time.perf_counter();z,w,v,L,F,y=readsource('joint',j)
 b=changed(z,w,v,j,check=(j==0))
 X=b['z'];j0=b['ids']
 t1=time.perf_counter()
 A=np.array([peaks(frame.simulate(p))for p in X]).reshape(-1,2)
 t2=time.perf_counter()
 B=np.array([signals(*net.both(x))for x in X]).reshape(-1,2,11)
 l=slices(X,2).mean(1) if len(X) else np.array([])
 assert np.isfinite(A).all()and np.isfinite(B).all()and np.isfinite(l).all()
 t3=time.perf_counter()
 save(path,j=j,y=A,F=B,L=l,factor=alpha,seconds=np.diff([t,t1,t2,t3]),**b)
 return j,t3-t
def read_alt(j):
 from holdout_cache import readsource
 z,w,v,L,F,y=readsource('joint',j)
 with np.load(AUX/f'g{j:03}.npz')as b:
  assert int(b['j'])==j and b['factor']==alpha
  i=b['ids'];w=w/b['adjust'][:,None]
  for arr,k in zip([z,w,L,F,y],['z','w','L','F','y']):arr[i]=b[k]
  for k in v:v[k][i]=b[k]
  a={k:b['upper_'+k]for k in v}
 return (z,w,v,L,F,y),a
def test():
 n=2048
 z,w,v=candidates(n,[76481,922],'joint')
 a={k:v[k]for k in ['time','peak','sign','hit','obs','exp']}
 x=changed(z,w,a,0,~(v['original']|v['ref']),True)
 print(n,len(x['ids']),'max',x['adjust'].max(),'OK')
def compute(nw,start,end):
 from holdout_cache import folder
 jobs=[j for j in range(start,end) if not (AUX/f'g{j:03}.npz').exists() and all((folder/f'f{k:04}.npz').exists() for k in [2*j,2*j+1])]
 print('jobs',jobs,flush=True)
 if not jobs:return
 t=time.monotonic()
 with ProcessPoolExecutor(nw,initializer=init)as ex:
  for i,f in enumerate(as_completed([ex.submit(task,j)for j in jobs])):
   j,dt=f.result();print(i+1,len(jobs),j,round(dt,1),round(time.monotonic()-t),flush=True)
