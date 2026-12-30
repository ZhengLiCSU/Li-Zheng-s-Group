"""Run a complete Duffing calculation from random inputs, not an HF lookup table.
Use 'verify' to compare with a previously held-out random block *after* the result is returned.
For example, 'python osc_online2.py run 8192 64 10903 1' selects the proposed two-scale method.
"""
from osc_lock2 import *
from osc_gold_fast import exact_peaks
from osc_prepaux import unit
def neural(z,lf):
 physics()
 from protocol import LF_and_NN,EVENT
 ix=np.flatnonzero(lf>=th[0]-EVENT['gate']-1.e-10)
 A=np.zeros(len(lf),bool)
 nn=lf.copy()
 for rows in np.array_split(ix,max(1,len(ix)//8192)):
  coarse,pred,_,mask=LF_and_NN(z[rows])
  np.testing.assert_allclose(coarse,lf[rows],rtol=2.e-10,atol=2.e-11)
  A[rows[mask]]=True
  nn[rows[mask]]=pred[mask]
 return nn,A,len(ix)
def get_fields(z,w,lf,nn,A):
 d,p,k=features(lf)
 amp=.45*z[:,2]+np.log(np.linalg.norm(z[:,3:],axis=1)/4)
 v=np.arcsinh(np.log(nn/lf)/.01)
 h=(amp-np.array([1.20,1.65,1.92])[k]+.012*d)/.16
 base=np.array([8.,15.,22.])[k]
 x=np.stack([d,np.log(np.maximum(w/nom[k],1.e-19)/base),np.clip(h,-3.,3.),np.clip(v,-3.,3.),A,z[:,0],z[:,1]],1)
 return x,k,p
def pilot(j,L):
 start=perf_counter()
 assert L==1
 st=[52787013,1713,j]
 z,w=sampler(st,TICK)
 lf=exact_peaks(z,256)
 t1=perf_counter()
 nn,A,pre=neural(z,lf)
 x,k,p=get_fields(z,w,lf,nn,A)
 t2=perf_counter()
 c=w@p/TICK
 aux=c.copy()
 for r in range(L-1):aux+=unit([88879,2827,j,r,7765])[0]
 aux/=L
 T=perf_counter()
 return (z,w,st,x,k,p,lf,aux,c),dict(index=j,LF256=TICK*L,repeat256_for_NN=pre,NN=int(A.sum()),seconds=np.diff([start,t1,t2,T]).tolist())
