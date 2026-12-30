"""Two-resolution realization of a conditional zero-integral control.
Development scan. Use only the affine filters for inner draws. For a given environment,
draw 32 harmonic coordinates conditional on an upcrossing, with probability of a time label
proportional to the probability of that two-time-point event."""
from frame_profile15 import *
from lf_frame import bankdev
from condlaw import rectangles,pair_draw
from transfer import matrices
from scipy.special import ndtr,ndtri
from numba import njit
from concurrent.futures import ProcessPoolExecutor,as_completed
def replicas(z,mu,A,bundle,R,rng):
 norm,t,X,L=bundle;n=len(z);K=L.shape[-1]
 C=np.cumsum(L.reshape(n,-1),1)
 assert np.min(C[:,-1])>1.e-8
 u=rng.random((n,R,3))
 vals=u[:,:,0]*C[:,-1:]
 pick=np.array([np.searchsorted(c,a,side='right')for c,a in zip(C,vals)]).reshape(-1)
 b,j=np.divmod(pick,K);comp=b%2
 sgn=np.where(b<2,1.,-1.)
 rows=np.repeat(np.arange(n),R)
 v=rng.normal(size=(n*R,32))
 d1=A[rows,comp,j,:]*(sgn/norm[rows,comp,j])[:,None]
 x=X[rows,b,j]
 r=u.reshape(-1,3)
 x1=-ndtri(np.maximum(ndtr(-x)*r[:,1],np.nextafter(0.,1.)))
 ok=j>0
 if ok.any():
  ix=rows[ok];lab=b[ok];l=j[ok];f=comp[ok]
  corr=t[ix,lab,l-1]
  d2=A[ix,f,l-1,:]*(sgn[ok]/norm[ix,f,l-1])[:,None]
  d2=(d2-d1[ok]*corr[:,None])/np.sqrt(1.-corr*corr)[:,None]
  x1[ok],x2=pair_draw(x[ok],X[ix,lab,l-1],corr,L[ix,lab,l],r[ok,1:])
  v[ok]+=(x2-(d2*v[ok]).sum(1))[:,None]*d2
 v+=(x1-(d1*v).sum(1))[:,None]*d1
 return v.reshape(n,R,32)
@njit(cache=True)
def replicas_count(U,L):
 m,n=U.shape[:2]
 h=np.zeros((m,n))
 for i in range(m):
  for r in range(n):
   count=0
   for c in range(2):
    x=0.
    for j in range(U.shape[-1]):
     y=U[i,r,c,j]
     if (y>=1. and x<1. and L[i,c,j]>0.)or(y<=-1. and x>-1. and L[i,c+2,j]>0.):count+=1
     x=y
   h[i,r]=1./max(1,count)
 return h
def classify(z,v,rng,R,compute,step=96):
 acc=[]
 for j in range(0,len(z),step):
  I=np.arange(j,min(len(z),j+step))
  keep=(v['obs'][I].sum(1)>0)&(v['exp'][I].sum(1)>1.e-8)
  J=I[keep]
  if not len(J):continue
  x=z[J]
  mu,A=matrices(x)
  P=rectangles(mu,A)
  # A role for repeated waveforms is to approximate conditional averages,
  # never to supply any new LF or HF target labels.
  y=replicas(x,mu,A,P,R,rng)
  U=mu[:,None]+(np.concatenate([x[:,None,6:],y],1)@A.reshape(len(x),-1,32).swapaxes(1,2)).reshape(len(x),R+1,2,-1)
  h=replicas_count(U,P[-1])
  np.testing.assert_allclose(1./h[:,0],v['obs'][J].sum(1))
  new=compute(U,h,P[-1],A,mu,y)
  acc.append((J,new))
 out={}
 for k,t in acc[0][1].items():
  out[k]=np.zeros((len(z),*t.shape[1:]))
  for J,it in acc:out[k][J]=it[k]
 return out
def framecore(bank,fam=1):
 (z,w,v,L,F,y),U=bank
 T=betas(z,w,v,[(2,fam)])[2,fam]
 p=np.array([.00243376196,.000424978956,3.11051958e-5])
 N=v['obs'].sum(1);w0=w/p
 true=(y.max(1)>=1.).astype(float)
 d=screening(z,w,v,U,4096)
 primary=w0*true[:,None]-T[0].mean(1)/p-1.
 alt=primary-projection(w,L,T[1].mean(0))/p
 pred=w0*d['S'][:,None]-T[0].mean(1)/p-1.
 return dict(N=N,risk=primary,alt=alt,pred=pred,score=w0,L=L,A=v['exp'].sum(1),B=U['exp'].sum(1),
  level=v['peak'].max(1),true=true,offset=z[:,0])
def diagnostic(U,h,L,A,mu,rep):
 return dict(amp=h)
def devone(j,seed,R):
 rng=np.random.default_rng([314915,seed,j])
 output=W15/f'rd_{seed}_{R}_{j}.npz'
 if output.exists():return j,0
 t=time.perf_counter()
 bank=bankdev(j)
 (z,w,v,L,F,y),U=bank
 a=framecore(bank)
 stat=classify(z,v,rng,R,diagnostic)
 save(output,**a,**stat,seconds=time.perf_counter()-t)
 return j,time.perf_counter()-t
def dev(nw,start,end,seed,R):
 t=time.perf_counter()
 with ProcessPoolExecutor(nw)as ex:
  for f in as_completed([ex.submit(devone,j,seed,R)for j in range(start,end)]):print(f.result(),int(time.perf_counter()-t),flush=True)
def load(a):
 v=[dict(np.load(k))for k in a]
 return {k:np.concatenate([h[k]for h in v])for k in v[0]if v[0][k].ndim>0}
