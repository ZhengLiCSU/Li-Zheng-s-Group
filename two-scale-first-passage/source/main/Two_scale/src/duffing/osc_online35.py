"""Nested amplitude resolution, conditional residual projection, and fixed HF budgets."""
from osc_live25 import *
from osc_choose35 import *
from osc_perf26 import screening
import json
@lru_cache(None)
def joint_profile(batch,parts):
 if batch==35:
  assert parts==32
  with np.load(D35/'joint_matched.npz') as f:
   return {tuple(k['code']):(p,a)for k,p,a in zip(json.loads(str(f['costs'])),f['intensity'],f['bias'])}
 with np.load(D29/f'policies_{batch}_{parts}.npz')as f:
  return {tuple(k):(p,a)for k,p,a in zip(json.loads(str(f['recipes'])),f['intensity'],f['bias'])}
@njit(cache=True)
def tabulate29(y,g,scale,mass,intensity,bias):
 n=len(y)
 out=np.empty((n,MESH))
 avg=np.zeros((n,3))
 for i in range(n):
  for j in range(MESH):
   k,b,r=identify(y[i],g[i],CEN[j])
   out[i,j]=intensity[k,b,r]/nom[k]*mass[j]*scale[i]
   for l in range(3):
    avg[i,l]+=bias[k,b,r,l]*mass[j]*scale[i]
 return out,avg
@njit(cache=True)
def pointbias29(y,g,I,B,ok,bias):
 out=np.zeros((len(I),3))
 for i in range(len(I)):
  if ok[i]:
   k,b,r=identify(y[I[i]],g[I[i]],CEN[B[i]])
   out[i]=bias[k,b,r]
 return out
def initial29(state,config,u,budget=131072):
 z,q,v,b0,r0=state
 case,key,ext,ver,m,h,batch,parts=config
 intensity,bias=joint_profile(batch,parts)[(case,key,ext,ver)]
 M=len(z)
 idx,rho=sample_units(r0,m,u[0],.035)
 total=b0.mean(0)
 if case in ('static','single','prior'):
  assert h==m
  I=idx
  wt=1./(M*rho)
  if case=='static':
   ix=static26()[key]
   G=np.broadcast_to(KNOTS[ix],(m,len(ix))).copy()
  elif case=='prior':G=KNOTS[onemesh(centers29(v[I],q[I]),*options35()[key])]
  else:G=single_grid(v[I],q[I],key,ver)
  Y=np.log(response_batch(z[I],G))
  total-=wt@b0[I]
  cost=m*G.shape[1]
 elif case=='local':
  cx=knots29(v[idx],q[idx],key)
  G0=KNOTS[cx]
  A=np.log(response_batch(z[idx],G0))
  if h==m:
   I=idx;wt=1./(M*rho);total-=wt@b0[I]
   Y,G=stage29(z[I],A,cx,ext,ver)
  else:
   bc,rc=predict29(v[idx],A,q[idx],G0)
   bc=bc*nom
   wc=1./(M*rho)
   total+=wc@(bc-b0[idx])
   J,pi=sample_units(rc/rho,h,u[1],.05)
   I=idx[J];wt=wc[J]/pi;total-=wt@bc[J]
   Y,G=stage29(z[I],A[J],cx[J],ext,ver)
  cost=key*m+ext*h
 else:raise ValueError(case)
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
 weights,H=tabulate29(Y,G,scale,-np.diff(mass),intensity,bias)
 total+=H.sum(0)
 Z=weights.sum()
 weights/=Z
 # Sort by direction only. Independent continuous draws on each interval, without replacing HF outcomes.
 table=np.cumsum(weights.ravel());table[-1]=1.
 left=np.cumsum(scale);left/=left[-1]
 if not (Z>0. and total.min()>-1.):raise ArithmeticError('profile')
 return dict(coarse_ids=idx,coarse_probability=rho,refine_probability=pi if h<m else np.ones(m),refined_local=J if h<m else np.arange(m),config=config,total=total,z=z[I],x=I,q=q[I],Y=Y,G=G,wt=wt,B=B,scale=scale,table=table,
  mass=mass,weights=weights,left=left,Z=Z,cost=cost,anchor=b0.mean(0),bias=bias,offset=H.sum(0))
def sample29(A,rnd,lower=.0003,upper=.0015):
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
 assert np.all((u[~ok]<1.5)|(u[~ok]>5.5))
 delta=pointbias29(A['Y'],A['G'],I,B,ok,A['bias'])
 S=S.astype(np.float64)+delta
 z=A['z'][I].copy();z[:,2]=u
 return z,W,S,I
