"""Design the two sampling resolutions from the variance of conditional probabilities."""
from osc_generate21 import *
from scipy.special import expit
import csv
def getdata(seed,j):
 with np.load(D21/f'lf_256_{seed}_{j:04d}.npz')as f:
  d={k:f[k] for k in ('z','q','y')}
 with np.load(D21/f'guide_640_{seed}_{j:04d}.npz')as f:
  np.testing.assert_array_equal(f['z'],d['z'])
  d.update(u=f['u'],med=f['y'])
 d['y']=np.log(d['y']);d['med']=np.log(d['med'])
 return d

def candidate_k(k,lo,hi):
 return np.round(np.linspace(lo,hi,k)).astype(int)
def pred(d,ix,shift=mid,slope=.45):
 v=d['y'][:,ix]
 t=KNOTS[ix]
 if ix[0]!=0:
  v=np.c_[v[:,0]-slope*(t[0]-KNOTS[0]),v]
  t=np.r_[KNOTS[0],t]
 if ix[-1]!=64:
  v=np.c_[v,v[:,-1]+slope*(KNOTS[-1]-t[-1])]
  t=np.r_[t,KNOTS[-1]]
 return polar_ctrl(v,t,d['q'],shift)
def truek(d):
 s=d['u'];v=d['med'];l=v[:,:-1];r=v[:,1:]
 a=[]
 for threshold in np.log(th):
  i,j=np.nonzero((l>=threshold)!=(r>=threshold))
  t=s[i,j]+(s[i,j+1]-s[i,j])*(threshold-l[i,j])/(r[i,j]-l[i,j])
  p=np.bincount(i,np.where(r[i,j]>=threshold,1.,-1.)*probcut(t),minlength=len(v))
  p+=(v[:,0]>=threshold)*probcut(s[:,0])
  p+=(v[:,-1]<threshold)*probcut(s[:,-1])
  a.append(p/d['q'])
 return np.column_stack(a)/nom
def grids():
 return [candidate_k(k,lo,hi)for k in [2,3,4,5,6,7,8,9,10,12,14,16,17,21,25,33,49,65]for lo,hi in [(0,64),(5,53),(8,48),(11,43),(10,40),(14,42),(12,38)]if hi-lo>=k-1]
def rel(v,axis=-1):
 return (v*v).mean(axis)
def residual(ix,d,e):
 # For an early feasibility estimate use a signed histogram in distance, pooled across directions.
 u=d['u'];a=d['y'];L=KNOTS[ix]
 j=(np.searchsorted(L,u,side='right')-1).clip(0,len(L)-2)
 t=(u-L[j])/(L[j+1]-L[j])
 m=np.arange(len(a))[:,None]
 y=a[m,ix[j]];v=a[m,ix[j+1]]
 interp=np.where(u<L[0],y+(u-L[0])*.45,np.where(u>L[-1],v+(u-L[-1])*.45,y+(v-y)*t))
 E=interp[:,:,None]+mid-np.log(th)
 k=np.abs(E).argmin(axis=2)
 event=d['med'][:,:,None]>=np.log(th)
 U=(E>=0)*1.-event
 error=rel(U*nom[k,None]/nom/e)
 dist=np.take_along_axis(E,k[:,:,None],axis=2)[:,:,0]
 i=(np.floor(11*np.arcsinh(dist/.006))+80).astype(int).clip(0,159)
 p=d['mass']/nom[k]/d['q'][:,None]
 q=(160*k+i).ravel()
 W=np.bincount(q,weights=p.ravel(),minlength=480)
 R=np.bincount(q,weights=(p*error).ravel(),minlength=480)
 return W,R
def calc(job):
 seed,j,step,l=job
 start=perf_counter()
 d=getdata(seed,j)
 e=np.array([1.04,.88,.96])
 t=truek(d)
 P=np.stack([pred(d,x)for x in grids()],1)
 B=np.concatenate([np.ones_like(t[:,None]),t[:,None],P],axis=1)
 r=np.einsum('iak,ibk->kab',B,B)
 s=(np.r_[1.,.5*np.ones(63),1.])
 d['mass']=np.tile(-np.diff(probcut(np.r_[KNOTS[0]-.03125,KNOTS+.03125])),(len(t),1))
 H=np.stack([residual(x,d,e)for x in grids()[l::step]])
 return r,H,perf_counter()-start
def pilot(nw,groups,K):
 parts=[]
 for seed in (380132,1865981):
  jobs=[(seed,j,K,j%K)for j in range(groups)]
  with ProcessPoolExecutor(nw)as ex:
   rr=[];h=np.zeros((len(grids()),2,480))
   for j,(a,b,sec) in enumerate(ex.map(calc,jobs)):
    rr.append(a);h[j%K::K]+=b
    if j%8==0:print(seed,j,sec,flush=True)
  parts.append((np.mean(rr,0)/4096,h/(groups*4096/K)))
 out=D21/f'fit_{groups}_{K}.npz'
 atomic(out,G=np.stack([q[0]for q in parts]),H=np.stack([q[1]for q in parts]))
def score(groups,K):
 d=np.load(D21/f'fit_{groups}_{K}.npz')
 G=d['G'];H=d['H'];x=grids()
 p=np.array([1.04,.88,.96])
 A=(G[:,:,1,1]-G[:,:,1,0]**2)/p**2
 B=G[:,:,1,2:]-G[:,:,1,0,None]*G[:,:,0,2:]
 C=np.diagonal(G[:,:,2:,2:],axis1=-1,axis2=-2)-G[:,:,0,2:]**2
 coef=B[0]/C[0]
 V=A.mean(1);P=np.mean((2*B*coef-C*coef**2)/p[None,:,None]**2,1)
 W,R=H[:,:,0],H[:,:,1]
 smooth=np.sqrt(np.maximum(.0,R/(W+1.e-22))+.000001)
 Q=(W*smooth).sum(2)*(R/smooth).sum(2)
 np.savez(D21/f'pre_{groups}_{K}.npz',V=V,P=P,Q=Q,coef=coef,W=W,R=R)
 print('angular',V,'mean',G[:,:,1,0])
 for k in [3,4,5,6,7,8,9,10,12,17,25,33,49,65]:
  ix=[j for j,a in enumerate(x)if len(a)==k]
  win=max(ix,key=lambda j:P[0,j]);opt=min(ix,key=lambda j:Q[0,j])
  print(k,x[win][[0,-1]],np.round(P[:,win]/V,3),x[opt][[0,-1]],np.round(np.sqrt(Q[:,opt]),3))
