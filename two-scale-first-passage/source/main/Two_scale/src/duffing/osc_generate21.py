"""Training and development only. Forcing directions and log-amplitudes are separate coordinates.
Re-use the common forcing time series across all log-amplitudes of a direction."""
from osc_polar20 import *
D21=X/'D21'
KNOTS=np.linspace(1.5,5.5,65)
@njit(cache=True,fastmath=False)
def along(path,g,k,C,h,n,step):
 nr,nc=g.shape
 u=np.zeros(nc);v=np.zeros(nc);peak=np.zeros((nr,nc))
 for a in range(nr):
  w=k[a];b=C[a]
  for j in range(nc):u[j]=v[j]=0.
  for t in range(n):
   x=path[a,t*2];y=path[a,t*2+1];z=path[a,t*2+2]
   for j in range(nc):
    U=u[j];V=v[j];p=g[a,j]
    A=rhs(U,V,w,b,p*x)
    B=V+h*A*.5;D=rhs(U+h*V*.5,B,w,b,p*y)
    E=V+h*D*.5;F=rhs(U+h*B*.5,E,w,b,p*y)
    G=V+h*F;H=rhs(U+h*E,G,w,b,p*z)
    u[j]=U+h*(V+2.*B+2.*E+G)/6.
    v[j]=V+h*(A+2.*D+2.*F+H)/6.
   if (t+1)%step==0:
    for j in range(nc):peak[a,j]=max(peak[a,j],abs(u[j]/.055),abs(v[j]/.38))
 return peak
def response(z,ords,res=256):
 s,c,t=base_grid(res)
 k=(2.*np.pi*1.1)**2*np.exp(.12*z[:,0]);b=2*.04*2*np.pi*1.1*np.exp(.15*z[:,1])
 A=.35*np.exp(.45*ords)
 if A.ndim==1:A=np.tile(A,(len(z),1))
 L=(z[:,3:11]@s.T+z[:,11:]@c.T)*t
 return along(np.ascontiguousarray(L),np.ascontiguousarray(A),k,b,10./res,res,max(1,res//640))
def chunk(a):
 j,seed,res,sz,tag=a
 dest=D21/f'{tag}_{res}_{seed}_{j:04d}.npz'
 if dest.exists():return j,0.
 t=perf_counter()
 rng=np.random.default_rng([9928731,8139379,seed,j])
 z=polar(dist.baseline(sz,rng)[0]);q=integrate(z)
 u=KNOTS if tag=='lf' else KNOTS[None,:]+(rng.random((sz,len(KNOTS)))-.5)*.0625
 y=np.vstack([response(z[i:i+512],u if u.ndim==1 else u[i:i+512],res)for i in range(0,len(z),512)])
 assert np.isfinite(y).all()and y.min()>0.
 if j%4==0:
  idx=np.arange(512)
  h=rng.integers(len(KNOTS),size=len(idx));p=z[idx].copy();p[:,2]=u[h]if u.ndim==1 else u[idx,h]
  np.testing.assert_allclose(y[idx,h],solve(p,res),rtol=1.e-9)
 atomic(dest,seed=seed,index=j,q=q,u=u,z=z,y=y)
 return j,perf_counter()-t
def batch(nw,seed,res,a,b,tag=0,sz=4096):
 t=perf_counter()
 with ProcessPoolExecutor(nw)as ex:
  fs=[ex.submit(chunk,(j,seed,res,sz,['lf','guide'][tag]))for j in range(a,b)]
  for i,g in enumerate(as_completed(fs)):
   x=g.result()
   if i<2 or not (i+1)%8 or i+1==len(fs):print(i+1,len(fs),x,int(perf_counter()-t),flush=True)
