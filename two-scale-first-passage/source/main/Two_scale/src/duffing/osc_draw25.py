"""Online amplitude partition, candidate draws and pilot update. No HF labels in the design."""
from osc_adapt25 import *
from scipy.special import logit
from scipy.interpolate import CubicSpline
def screening(seed,M=131072):
 z=polar(dist.baseline(M,np.random.default_rng(seed))[0])
 pieces=[]
 for start in range(0,M,8192):
  q=angular_ratio(z[start:start+8192])
  v=compactmap(z[start:start+8192])
  b,r=evaluate23(-1,v,np.empty((len(v),0)),q)
  pieces.append((q,v,b*nom,r))
 q,v,b,r=[np.concatenate(j)for j in zip(*pieces)]
 return z,q,v,b,r
def sample_units(scores,m,u,eps):
 a=pay(safe(scores,eps),m)
 s=np.cumsum(a);s[-1]=float(m)
 ids=np.searchsorted(s,np.arange(m)+u,side='right')
 if len(ids)!=m or np.any(np.diff(ids)<1):raise ArithmeticError('inclusion')
 return ids,a[ids]

def weighted_profile(Y,G,q):
 # Integrate every crossing of an interval-wise linear approximation under the true amplitude CDF.
 cols=[]
 for k in range(3):
  edge=threshold[k]-mid[k]
  status=Y>=edge
  i,j=np.where(status[:,:-1]!=status[:,1:])
  t=G[i,j]+(G[i,j+1]-G[i,j])*(edge-Y[i,j])/(Y[i,j+1]-Y[i,j])
  p=np.bincount(i,weights=np.where(status[i,j+1],1.,-1.)*probcut(t),minlength=len(Y))
  p+=status[:,0]*probcut(G[:,0])+(~status[:,-1])*probcut(G[:,-1])
  cols.append(p/q)
 return np.column_stack(cols)
@njit(cache=True)
def score_cells(y,g,p,mass,cal):
 ny=len(y)
 out=np.empty((ny,MESH))
 for i in range(ny):
  for j in range(MESH):
   k,b,r=identify(y[i],g[i],CEN[j])
   out[i,j]=cal[k,b,r]/nom[k]*mass[j]*p[i]
 return out
@njit(cache=True)
def sign_at(y,g,i,x):
 a=np.empty(len(x))
 for j in range(len(x)):
  t=x[j]
  if t<1.5:a[j]=-1.e6
  elif t>5.5:a[j]=1.e6
  else:a[j]=interp24(y[i[j]],g[i[j]],t)[0]
 return a
@lru_cache(None)
def inverse_cdf():
 # Use the monotone logit of the survival probability. Newton updates remove interpolation error.
 a=np.linspace(-5.6,9.25,24001);p=probcut(a)
 return CubicSpline(logit(p[::-1]),a[::-1])
def invert(u):
 # u is a survival probability from the excitation law.
 assert u.max()<1. and u.min()>0.
 z=logit(u);s=inverse_cdf()(z)
 a=(z>=inverse_cdf().x[0])&(z<=inverse_cdf().x[-1])
 if not np.all(a):
  from scipy.optimize import brentq
  for k in np.flatnonzero(~a):s[k]=brentq(lambda t:probcut(t)-u[k],-9.5,9.5)
 s+=((probcut(s)-u)/density(s))
 if not np.isfinite(s).all():raise ArithmeticError('inverse CDF')
 return s
@lru_cache(None)
def calib24(key):
 with np.load(D24/'calibration_24.npz')as f:return f['laws'][list(f['keys']).index(key)]
@lru_cache(None)
def calib25(key,h,version):
 with np.load(D25/f'law_{version-5}_28.npz')as f:
  k=np.flatnonzero((f['seq']==[key,h,version]).all(1))
  assert len(k)==1
  return f['laws'][k[0]]
def initial(state,config,u,calib=None,budget=131072):
 # Priors apply to directions, not to HF labels. All second-stage inclusion probabilities
 # are conditional on the first-stage sample and its coarse amplitudes.
 z,q,v,b0,r0=state
 case,key,ext,ver,m,h=config
 M=len(z)
 if case=='fixed':
  with np.load(X/'D26'/'common_40_4_131072_131072.npz')as tb:
   ix=np.flatnonzero(tb['nodes'][key])
   if calib is None:calib=tb['laws'][key]
  case='flat'
 else:ix=grids()[key]
 idx,rho=sample_units(r0,m,u[0],.035)
 total=b0.mean(0)
 if case=='flat':
  assert h==m
  I=idx
  wt=1./(M*rho)
  G=np.broadcast_to(KNOTS[ix],(m,len(ix))).copy()
  Y=np.log(response(z[I],G))
  total-=wt@b0[I]
  cost=m*len(ix)
  if calib is None:calib=calib24(key)
 elif case in ('equal','unequal','nested'):
  cx=grids()[ext]if case=='nested'else ix
  A=np.log(response(z[idx],KNOTS[cx]))
  bc,rc=evaluate23(ext if case=='nested'else key,v[idx],A,q[idx])
  bc=bc*nom
  wc=1./(M*rho)
  total+=wc@(bc-b0[idx])
  if case=='equal':
   assert h==m
   J=np.arange(m);pi=np.ones(m)
  else:
   J,pi=sample_units(rc/rho,h,u[1],.05)
  I=idx[J];wt=wc[J]/pi;total-=wt@bc[J]
  if case=='nested':
   rest=np.setdiff1d(ix,cx)
   G=np.broadcast_to(KNOTS[ix],(h,len(ix))).copy()
   Y=np.empty_like(G);mask=np.isin(ix,cx)
   Y[:,mask]=A[J][:,np.isin(cx,ix)]
   Y[:,~mask]=np.log(response(z[I],KNOTS[rest]))
   cost=len(cx)*m+len(rest)*h
   if calib is None:calib=calib24(key)
  else:
   indices=adapt25(np.ascontiguousarray(A[J]),cx,ext,ver)
   known=np.isin(indices,cx)
   assert np.all(known.sum(1)==len(cx))
   G=KNOTS[indices]
   Y=np.empty_like(G)
   Y[known]=A[J].ravel()
   Y[~known]=np.log(response(z[I],G[~known].reshape(h,ext))).ravel()
   cost=len(cx)*m+ext*h
   if calib is None:calib=calib25(key,ext,ver)
 else:raise KeyError(case)
 left_over=budget-int(cost)
 if left_over<0 or left_over>h:raise ArithmeticError(('budget',budget,cost,h))
 if left_over:
  # Spend the small integer remainder on one additional knot for each of these directions.
  # Every other row is right padded at the existing terminal knot for array operations.
  p0=np.arange(left_over);jj=np.argmax(np.diff(G[:left_over],axis=1),axis=1)
  x0=.5*(G[p0,jj]+G[p0,jj+1])
  y0=np.log(response(z[I[:left_over]],x0[:,None]))[:,0]
  G=np.c_[G,G[:,-1]];Y=np.c_[Y,Y[:,-1]]
  G[p0,-1]=x0;Y[p0,-1]=y0
  order=np.argsort(G[p0],axis=1)
  G[p0]=np.take_along_axis(G[p0],order,axis=1)
  Y[p0]=np.take_along_axis(Y[p0],order,axis=1)
  cost+=left_over
 # Gaps at the two ends are filled only in the approximation, never in the true event.
 B=weighted_profile(np.c_[Y[:,0]-.45*(G[:,0]-1.5),Y,Y[:,-1]+.45*(5.5-G[:,-1])],np.c_[np.full(h,1.5),G,np.full(h,5.5)],q[I])
 total+=wt@B
 mass=probcut(np.linspace(1.5,5.5,MESH+1))
 scale=wt/q[I]
 weights=score_cells(Y,G,scale,-np.diff(mass),calib)
 Z=weights.sum()
 weights/=Z
 # Sort by direction only. Independent continuous draws on each interval, without replacing HF outcomes.
 table=np.cumsum(weights.ravel());table[-1]=1.
 left=np.cumsum(scale);left/=left[-1]
 if not (Z>0. and total.min()>-1.):raise ArithmeticError('profile')
 return dict(config=config,total=total,z=z[I],x=I,q=q[I],Y=Y,G=G,wt=wt,B=B,scale=scale,table=table,
  mass=mass,weights=weights,left=left,Z=Z,cost=cost,anchor=b0.mean(0))
def amplitude(A,rnd,lower=.0003,upper=.0015):
 # Exact likelihood ratios with respect to the product of the angular empirical law
 # and the log-amplitude distribution, including both unbounded tails.
 U=rnd[:,0];ind=np.searchsorted(A['table'],U,side='right')
 I,B=np.divmod(ind,MESH)
 mass=A['mass']
 wcell=mass[B]-mass[B+1]
 surv=mass[B+1]+rnd[:,1]*wcell
 share=1.-lower-upper
 W=A['scale'][I]*wcell/(share*A['weights'][I,B])
 for rate,lo,hi,span in [(lower,mass[0],1.,rnd[:,2]<lower),(upper,0.,mass[-1],rnd[:,2]>=1.-upper)]:
  if span.any():
   I[span]=np.searchsorted(A['left'],U[span],side='right')
   surv[span]=lo+(hi-lo)*rnd[span,1]
   W[span]=A['scale'].sum()*(hi-lo)/rate
 u=invert(surv)
 ok=(rnd[:,2]>=lower)&(rnd[:,2]<1.-upper)
 assert np.all(abs(u[ok]-CEN[B[ok]])<=.5*DX+1.e-8)
 S=(sign_at(A['Y'],A['G'],I,u)[:,None]+mid>=threshold)
 z=A['z'][I].copy();z[:,2]=u
 return z,W,S,I
def trial(seed,n,M):
 st=perf_counter()
 cfgs=[('flat',105,0,-1,3971,3971),('equal',64,16,6,4681,4681),('unequal',58,24,6,7604,2293),('nested',111,85,-1,5087,929)]
 rng=np.random.default_rng(seed)
 state=screening([688689,seed,427],M)
 s=perf_counter()
 print('screen',M,round(s-st,4),flush=True)
 rand=rng.random((n,3));U=rng.random(2)
 for j,conf in enumerate(cfgs+cfgs):
  t=perf_counter();A=initial(state,conf,U)
  z,w,S,I=amplitude(A,rand)
  u=perf_counter()
  a=solve(z,640);Y=(a[:,None]>=th)
  p=w@(Y-S*1.)/len(w)+A['total']
  print(conf,'width',A['cost'],'time',np.round(np.diff([t,u,perf_counter()]),4),'P',np.round(p/nom,5),
        'differences',np.sum(Y!=S,0),'d',np.sqrt(np.mean((w[:,None]/nom*(Y-1.*S))**2)).round(3),flush=True)
