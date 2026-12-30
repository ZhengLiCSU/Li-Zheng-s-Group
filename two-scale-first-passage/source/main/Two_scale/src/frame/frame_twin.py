"""Matched fixed-number HF allocation for the nonlinear plane frame.
Two resolutions of signed response, with all common quantities visible before sampling."""
from design import *
from assessment import moments,historical
from adapt import glm
from resolution import localized
from scipy.special import log_ndtr
from concurrent.futures import ProcessPoolExecutor
import sys,time
BUDGET=[(n,h)for n in (2048,4096,8192)for h in [32,64]]
R=D/'twin_frame'
scale_ref=np.array([.00245,.00043,.000031])
def data(j):
 z,w,y,a,f=historical(j)
 u=np.load(D/f'dev/stat{j}.npz')
 v={name:u[name]for name in ['peak','time','sign']}
 return z,w,a,f,v,y
def subset(d,s):
 z,w,a,f,v,y=d
 return z[s],w[s],a[s],f[s],{k:u[s]for k,u in v.items()},y[s]
def joint(p):return np.clip(p[:,0]+(1.-p[:,0])*p[:,1],0.,1.)
def setup(z,w,a,f,v,h,read,fit='median',n0=6):
 ml=np.log(a)
 sl=scales(z)
 mt,st,ok=localized(z,a,f,v,fit)
 ok[:,0]&=(f[:,0,1]==4)
 mt=np.where(ok,mt,ml);st=np.where(ok,st,sl)
 pre=outside(z,h)
 norm=np.linalg.norm(w/scale_ref,axis=1)
 p=joint(ndtr(mt/st))
 q=joint(ndtr(ml/sl))
 hazard=np.sqrt(np.maximum(0,p*(1.-p)+.03*(p-q)**2))
 importance=norm*hazard
 importance[pre]=-1.
 chosen=np.argsort(-importance,kind='stable')[:max(0,min(n0,h-1)-len(pre))]
 j=np.r_[pre,chosen].astype(int)
 # Only these high-fidelity labels are known at this point.
 obs=np.log(np.array([read(int(i))for i in j],float)).reshape(-1,2)
 post=obs[len(pre):]
 al,bl=glm(ml,sl,chosen,post)
 at,bt=glm(mt,st,chosen,post)
 return dict(ml=al,sl=bl,mt=at,st=bt,ok=ok,j=j,norm=norm,obs=obs)
def columns(m,state):
 if m=='neural':return state['ml'],state['sl']
 if m=='tangent':return state['mt'],state['st']
 if m=='average':
  v=state['st']**2/(state['st']**2+state['sl']**2)
  c=v*state['ml']+(1-v)*state['mt']
  s=np.sqrt(v*state['sl']**2+(1-v)*state['st']**2+v*(1.-v)*(state['ml']-state['mt'])**2)
  return c,s
 raise KeyError(m)
def target(sig,z):
 if len(sig)==1:return ndtr(z*sig[0])
def rival(state,scheme):
 label=scheme[0]
 mt,st=columns('tangent',state)
 ml,sl=columns('neural',state)
 ok=state['ok']
 if label=='avg':
  m,s=columns('average',state);return joint(ndtr(m/s))
 if label=='power':
  b,k=scheme[1:]
  return joint(stdtr(k,mt/(b*st)))
 if label=='const':
  return joint(ndtr(mt/scheme[1]))
 if label=='u':
  return joint(ndtr(mt/(st*scheme[1])))
 if label=='blend':
  b,g,a=scheme[1:]
  return joint((1-g)*ndtr(mt/(b*st))+g*ndtr(mt/(a*st)))
 if label=='physical':
  b,g,a=scheme[1:]
  return joint((1-g)*ndtr(mt/(b*st))+g*ndtr(mt/(a*sl)))
 if label=='separate':
  b,g,a=scheme[1:]
  return joint((1-g)*ndtr(mt/(b*st))+g*ndtr(ml/(a*sl)))
 if label=='rms':
  b,g,a=scheme[1:]
  return joint(ndtr(mt/np.sqrt((1-g)*(b*st)**2+g*(a*sl)**2)))
 if label=='knn':return joint(ndtr(ml/sl))
 if label=='gap':
  b,g,a=scheme[1:]
  return joint(ndtr(mt/np.sqrt((b*st)**2+g*np.maximum(0.,abs(mt-ml)-a*sl)**2)))
 raise KeyError(label)
def pps(state,ctrl,law,h,guard=.03):
 p=rival(state,law)
 r=state['norm']*np.sqrt(np.maximum(0.,p*(1.-p)+(ctrl-p)**2))
 use=np.ones(len(p),bool);use[state['j']]=False
 pi=np.ones(len(p))
 pi[use]=allocation(r[use],h-len(state['j']),guard)
 return pi

def vcheck(state,ctrl,pi,w,Y,exact=True):
 E=w*((Y-ctrl)/len(w))[:,None]
 vx=(1./pi-1.)@(E*E)
 if not exact:return vx
 A=phaseplan(pi,np.arange(len(w)))
 return moments(A,E,pi)
def probes():
 laws=[('avg',),('knn',)]
 for scale in [.35,.5,.7,.85,1.,1.25,1.5,2.,3.,4.,6.]:
  laws.extend([('u',scale),('const',scale*.0002)])
 for val in [.35,.5,.8,1.]:
  for nu in [2.,4.,7.,12.,20.]:laws.append(('power',val,nu))
 for lab in ['blend','physical','separate','rms','gap']:
  for g in [.001,.015,.06,.18]:
   for b in [.55,.92]:
    for a in ([1.6,3.] if lab=='blend' else [.45,1.]):laws.append((lab,b,g,a))
 return laws
def devone(j):
 d=data(j);rows=[];times=time.perf_counter()
 for n,h in BUDGET:
  scores=[]
  for off in range(0,8192,n):
   z,w,a,f,v,y=subset(d,slice(off,off+n))
   truth=y.max(1)>=1.
   state=setup(z,w,a,f,v,h,lambda i:y[i])
   ctrl=(state['mt'].max(1)>=0.).astype(float)
   bank=[]
   # Work on the narrow union where any model has activity. Intensities use the full denominator.
   for law in probes():
    pi=pps(state,ctrl,law,h)
    val=vcheck(state,ctrl,pi,w,truth,False)
    bank.append(val)
   scores.append(bank)
  rows.append(np.mean(scores,0))
 print(j,round(time.perf_counter()-times,3),flush=True)
 return np.array(rows)
