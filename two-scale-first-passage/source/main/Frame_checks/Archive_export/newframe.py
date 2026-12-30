from pathlib import Path
import numpy as np,time,json,os,sys
import frame_online18 as t
from frame_projection18 import bankdev,loadone,columns,evalfit,DB,G
from Table7_MFMC.nested_frame import moments,conditional,groups,data,allocate
M=t.M
speeds=np.array([47.5,42.5,37.5])
def tilt(z,w):
 a=np.log(speeds/35.)/.12
 b=np.log(np.array([50.,45.,40.])/35.)/.12
 np.testing.assert_allclose(w[:,1:]/w[:,:1],np.exp((b[1:]-b[0])*z[:,:1]-.5*(b[1:]**2-b[0]**2)),rtol=1.e-10)
 return w*np.exp((a-b)*z[:,:1]-.5*(a*a-b*b))
def choose(z,q,v,n,h,d,s):
 return t.candidate(z,q*t.nom/s,v,n,h,d,'Single')
def features(z,w,v,r):
 return t.columns18(z,w,v,r,t.modelset(2),16)
ks=[1,2,4,8,16,32]
arms=['environment','harmonic','split']
def dev():
 start=time.perf_counter()
 pp=Path('dev');pp.mkdir(exist_ok=True)
 for j in range(20):
  if (pp/f'pilot{j}.npz').exists():continue
  (z,w,v,L,F,y),U=bankdev(j)
  q=tilt(z,w);d=t.screening(z,w,v,U,2048)
  np.savez(pp/f'pilot{j}.npz',theta=(q*d['S'][:,None]).mean(0))
 s=np.mean([np.load(pp/f'pilot{j}.npz')['theta'] for j in range(16)],0)
 print('pilot',s,flush=True)
 for j in range(20):
  dest=pp/f'g{j}.npz'
  if dest.exists():continue
  (z,w,v,L,F,y),U=bankdev(j)
  q=tilt(z,w);d=t.screening(z,w,v,U,2048)
  a=loadone(j)
  np.testing.assert_allclose(a['P'],d['S'])
  X=features(z,w,v,a['amp'])
  D=np.c_[q/s*d['S'][:,None],w/t.nom*L[:,None],X]
  D-=D.mean(0)
  gram=D.T@D/M
  V=w/t.nom*(L-d['j'])[:,None]
  pen=[]
  for n,h in t.COMB:
   p=choose(z,q,v,n,h,d,s)
   pen.append(V.T@((1./p-1.)[:,None]*V)/M)
  key,mat=data(q,y,F,v['peak'],U['peak'])
  np.savez(dest,gram=gram,pen=pen,**{'m'+str(k):moments(groups(key,mat,k)) for k in ks})
  print('dev',j,round(time.perf_counter()-start,3),flush=True)
 def av(key,a=0,b=20):
  return np.mean([np.load(pp/f'g{j}.npz')[key] for j in range(a,b)],axis=0)
 gg=av('gram');pen=av('pen')
 tr=(av('gram',0,16),av('pen',0,16));va=av('gram',16,20);vp=av('pen',16,20)
 beta=np.zeros((3,len(t.COMB),DB+2*G,3));risks=[];regs=[]
 for i,(e,u) in enumerate([(384,0),(0,384),(192,192)]):
  idx=columns(e,u);risk=[];reg=[]
  for m,setting in enumerate(t.COMB):
   a0,r0=min((np.mean(evalfit((va,vp[m]),tr,tr[1][m],r,idx)[1]),r)for r in (1e-6,1e-5,1e-4,.001,.003,.01))
   beta[i,m,idx]=evalfit((gg,pen[m]),(gg,pen),pen[m],r0,idx)[0]
   risk.append(a0);reg.append(r0)
  risks.append(risk);regs.append(reg)
 np.savez('design.npz',beta=beta,s=s,risks=risks,ridge=regs,settings=t.COMB,**{'m'+str(k):av('m'+str(k))for k in ks})
 print('risks',np.array(risks),'seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':dev()
