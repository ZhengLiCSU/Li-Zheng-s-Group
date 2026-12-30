"""Control for the difference between crossing once and counting all entries.
The directions are chosen from the six physical variables, never the observed harmonics.
"""
from pathlib import Path
from math import sqrt,erfc
from numba import njit
import numpy as np,sys,time
from transfer import matrices,D
from scipy.special import ndtr
from concurrent.futures import ProcessPoolExecutor
@njit(cache=True)
def cdf(x):
 return .5*erfc(-x*.7071067811865476)
@njit(cache=True)
def interval(a,b):
 if a>=b:return 0.
 if a>0:return cdf(-a)-cdf(-b)
 return cdf(b)-cdf(a)
@njit(cache=True)
def prob1(t,b): # r*b > t
 if abs(b)<1.e-14:
  if t<0:return -1.e60,1.e60
  return 1.e60,-1.e60
 if b>0:return t/b,1.e60
 return -1.e60,t/b
@njit(cache=True)
def oned(m,h,sg):
 # m[t] and h[t] are the deterministic and scalar coefficients of the same observable
 p=0.
 L=-1.e60;R=1.e60
 for c in range(m.shape[0]):
  prevl=-1.e60;prevr=1.e60
  for i in range(m.shape[1]):
   a,b=prob1(1.-sg*m[c,i],sg*h[c,i])
   p+=interval(max(a,prevl),min(b,prevr))
   if a==-1.e60:
    prevl=b;prevr=1.e60
   elif b==1.e60:
    prevl=-1.e60;prevr=a
   else:prevl=-1.e60;prevr=1.e60
   L=max(L,prevl);R=min(R,prevr)
 return p,L,R
@njit(cache=True)
def weight(u,h,r):
 # Nonfailure set is a single interval in the scalar normal coordinate.
 m=u-r*h
 p1,l1,u1=oned(m,h,1.)
 p2,l2,u2=oned(m,h,-1.)
 l=max(l1,l2);t=min(u1,u2)
 pu=1. if l>=t else cdf(l)+cdf(-t)
 return pu/(p1+p2) if p1+p2>0 else 0.
@njit(cache=True)
def allweights(U,H,R,pick):
 out=np.zeros(R.shape)
 for i in range(len(U)):
  if not pick[i]:continue
  for k in range(R.shape[1]):
   out[i,k]=weight(U[i],H[i,k],R[i,k])
 return out
def directions(mu,A,K):
 # principal harmonic directions of the standard-normal-linearized force at likely near-limit responses
 B=A.reshape(len(A),-1,32)
 norm=np.maximum(1.e-13,np.linalg.norm(B,axis=2))
 B=B/norm[:,:,None]
 d=(1.-np.abs(mu.reshape(len(A),-1)))/norm
 d=np.maximum(d,0.)
 logw=-.5*d*d
 W=np.exp(logw-logw.max(1,keepdims=True))
 scale=np.einsum('ni,nij,nik->njk',W,B,B,optimize=True)
 u,V=np.linalg.eigh(scale)
 return V[:,:,::-1][:,:,:K].copy()
def sample(z,mu,A,K):
 U=mu+np.einsum('nfkl,nl->nfk',A,z[:,6:])
 ev=np.concatenate([U>=1.,U<=-1.],1)
 ev[:,:,1:]=ev[:,:,1:]&(~ev[:,:,:-1])
 count=ev.sum((1,2))
 pick=count>0
 V=directions(mu,A,K)
 H=np.ascontiguousarray((A.reshape(len(A),-1,32)@V).swapaxes(1,2)).reshape(len(A),K,2,-1)
 R=(z[:,None,6:]@V)[:,0,:]
 W=allweights(U,H,R,pick)
 assert np.isfinite(W).all() and (W>=0.).all() and (W<1.00001).all(),W.max()
 return pick[:,None]-W*count[:,None]
def slices(z,K=6,step=64):
 out=[]
 for j in range(0,len(z),step):
  x=z[j:j+step];mu,A=matrices(x)
  out.append(sample(x,mu,A,K))
 return np.vstack(out)
