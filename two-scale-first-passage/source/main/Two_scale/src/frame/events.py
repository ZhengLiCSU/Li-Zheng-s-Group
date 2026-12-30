"""Conditional on the six environmental/structural variables, affine observables of 32 harmonics."""
import numpy as np,time,sys
from transfer import D,matrices,save,ProcessPoolExecutor
from excursions import laplace,ndtr
def make(z,offset=0.,stride=1):
 mu,A=matrices(z)
 A=A[:,:,stride-1::stride,:];mu=mu[:,:,stride-1::stride]
 # normalized projections for positive and negative excursion starts, including the first time.
 col=np.maximum(np.linalg.norm(A,axis=3),1.e-14)
 R=np.einsum('nfkl,nfkl->nfk',A[:,:,1:],A[:,:,:-1])/(col[:,:,1:]*col[:,:,:-1])
 UR=mu+np.einsum('nfkl,nl->nfk',A,z[:,6:])
 out=dict(peak=np.abs(UR).max(2),time=np.argmax(np.abs(UR),axis=2))
 sig=np.sign(np.take_along_axis(UR,out['time'][:,:,None],axis=2)[:,:,0]);out['sign']=sig
 X=np.concatenate([(1.-offset-mu)/col,(1.-offset+mu)/col],axis=1)
 t=np.concatenate([R,R],axis=1)
 L=np.zeros_like(X)
 L[:,:,0]=ndtr(-X[:,:,0])
 a=X[:,:,1:];b=X[:,:,:-1];sel=(a<10.)&(b>-10.)
 L[:,:,1:][sel]=laplace(a[sel],b[sel],t[sel])
 e=np.concatenate([UR>=1.-offset,UR<=-1.+offset],axis=1)
 e[:,:,1:] = e[:,:,1:]&(~e[:,:,:-1])
 M=e.sum(2);S=L.sum(2)
 out.update(obs=M,exp=S)
 return out
def assemble(z,step=96):
 out={}
 for k in range(0,len(z),step):
  r=make(z[k:k+step])
  for key,m in r.items():out.setdefault(key,[]).append(m)
 return {k:np.concatenate(a)for k,a in out.items()}
