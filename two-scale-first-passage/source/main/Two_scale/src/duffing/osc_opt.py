"""Shared loss for one- and two-scale allocation at equal phase-space sample counts."""
from osc_screen import *
from scipy.optimize import minimize
from scipy.special import expit
def amounts(n):
 a=int(round(.21*n));b=int(round(.34*n))
 return np.array([a,b,n-a-b])
def tabulate(j):
 d=np.load(loc('train_lf',j))
 m,p,k=features(d['lf'])
 w=d['w']/nom[k]
 r=((d['fine'][:,None]>=th)*1.-p)*d['w'][:,None]/nom
 return (m,w,k,r)
def compress(z,k,fac=1.):
 d,w,K,r=z
 a=K==k
 d=d[a];w=w[a];r=r[a]
 u=np.rint(32*fac*np.arcsinh(d/2)).astype(int)
 j=np.rint(7*fac*np.log(np.maximum(w,1.e-30))).astype(int)
 idx,ix=np.unique(np.c_[u,j],axis=0,return_inverse=True)
 n=np.bincount(ix).astype(float)
 x=np.bincount(ix,weights=d)/n;y=np.bincount(ix,weights=w)/n
 e=np.column_stack([np.bincount(ix,weights=p**2) for p in r.T])
 return x,y,n,e
def combine():
 parts=[tabulate(j)for j in range(20)]
 Z=tuple(np.concatenate(t)for t in zip(*parts))
 for k in range(3):
  x,y,n,e=compress(Z,k)
  print('cells',k,len(x),flush=True)
  np.savez(W/f'cell{k}.npz',d=x,w=y,count=n,e=e)
def rankscore(x,par):
 # (kernel exponent nu == 0 -> Gaussian, >0 -> Student, -1 -> Laplace)
 a,b,r,c1,c2,nu,floor=par
 if nu==0.:
  s=(1-r)*np.exp(-.5*((x-c1)/a)**2)
  if r>0:s+=r*np.exp(-.5*((x-c2)/b)**2)
 elif nu==-1.:
  s=(1-r)*np.exp(-np.abs(x-c1)/a)
  if r>0:s+=r*np.exp(-np.abs(x-c2)/b)
 else:
  s=(1.-r)*(1.+((x-c1)/a)**2/nu)**(-.5*(nu+1.))
  if r>0:s+=r*(1.+((x-c2)/b)**2/nu)**(-.5*(nu+1.))
 return s
@njit(cache=True)
def allocate_weighted(u,C,n,eps):
 M=C.sum()
 lower=eps*n/M
 p=u.copy()
 t=n/(u@C+1.e-180)
 for _ in range(80):
  sat=0.;l=0.;s=0.
  for j in range(len(u)):
   if u[j]*t>=1.:sat+=C[j]
   elif u[j]*t<lower:l+=C[j]
   else:s+=u[j]*C[j]
  if s==0.:t*=.5;continue
  q=(n-sat-l*lower)/s
  if abs(q-t)<max(1.e-40,t*1.e-12):
   t=q;break
  if q<=0.:q=.5*t
  t=q
 for j in range(len(u)):
  p[j]=min(1.,max(u[j]*t,lower))
 return p
def fit(arg):
 k,n,family=arg
 d=np.load(W/f'cell{k}.npz');x,w,C,E=[d[t]for t in ['d','w','count','e']]
 H=amounts(n)[k]*20
 label=family.split('_')[0];double=family.endswith('2')
 def params(a):
  if double:
   b1,m1,b2,m2,r,pad=a[:6]
   w1=np.exp(b1);w2=w1*np.exp(b2)
  else:
   b1,m1,pad=a[:3];w1=w2=np.exp(b1);m2=m1;r=0.
  nu=np.exp(a[-1])if label=='t'else (-1. if label=='lap'else 0.)
  return np.array([w1,w2,r,m1,m2,nu,pad])
 def values(a):
  z=params(a);ch=rankscore(x,z)
  p=allocate_weighted(w*ch,C,H,z[-1])
  if abs(C@p-H)>.00001:raise ValueError('bad intensity')
  return ((1./p-1.)@E)/(20.*TICK**2)
 def risk(a):
  f=values(a)
  return np.log(f.sum())
 b=(-2.4,3.5);sh=(-5.,8.);pad=(.001,.65)
 if double:
  bounds=[b,(-2.,2.),(np.log(1.5),np.log(50.)),(-8.,12.),(1.e-5,.92),pad]
  starts=[[0.,-.25,2.1,.15,.19,.08],[-.2,-.2,1.4,-1.,.13,.23],[.45,-.2,2.2,3.,.08,.12]]
 else:
  bounds=[b,sh,pad]
  starts=[[1.6,0.,.1],[.3,-.2,.25],[2.,1.8,.04]]
 if label=='t':
  bounds+=[(-3.5,4.5)]
  starts=[x+[nu]for x,nu in zip(starts,[1.1,-.65,2.6])]
 out=[]
 for a in starts:
  r=minimize(risk,a,bounds=bounds,method='L-BFGS-B',options={'maxiter':80,'eps':4.e-6,'ftol':2.e-10})
  out.append((r.fun,r.x))
 a=min(out,key=lambda j:j[0])[1]
 return np.r_[params(a),values(a)]
FAMILIES=['gauss_1','gauss_2','t_1','t_2','lap_1','lap_2']
def batch(nw):
 if not (W/'cell2.npz').exists():combine()
 tasks=[(k,n,a)for n in (2048,4096,8192)for k in range(3)for a in FAMILIES]
 with ProcessPoolExecutor(nw)as p:
  v=np.stack(list(p.map(fit,tasks))).reshape(3,3,len(FAMILIES),-1)
 np.savez(W/'alloc.npz',v=v,labels=FAMILIES)
 for n in range(3):
  for k in range(3):
   z=v[n,k,:,7:].sum(1)**.5*100
   print(n,k,z.round(4),'gain gaussian',round(100*(1-z[1]/z[0]),3),'best single',np.argmin(z[::2]),'twin',np.argmin(z[1::2]),flush=True)
