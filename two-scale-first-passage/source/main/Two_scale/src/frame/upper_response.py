"""Two linear observable filters at the gravity tangent. They only construct auxiliary measures."""
from generate import D,Plane,save,np,ProcessPoolExecutor,sys,time,os
from wind import basis,forces,t as clock,power,height,j as story
from scipy.fft import rfft,irfft
from functools import lru_cache
from numba import njit
from pathlib import Path
L=D/'upper_filters'
S=np.arange(-6.,6.01,.5);R=np.arange(-5.,5.01,1.)
G=np.arange(0.,8.0001,.025)
def init():
 global model
 model=Plane()

def factors():
 paths=[L/f'I_{i}_{j}.npz'for i in range(len(S))for j in range(len(R))]
 data=[np.load(p)for p in paths]
 H=np.array([d['I'] for d in data]).reshape(len(data),-1)
 bias=np.array([d['bias'] for d in data]).reshape(len(S),len(R),2)
 v,Q=np.linalg.eigh(H@H.T)
 Q=Q[:,::-1];v=v[::-1]
 print('relative singular values',np.sqrt(np.maximum(0,v[:22])/v[0]),flush=True)
 # SVD in mechanical variables, remove terms with small singular value.
 r=min(25,int(np.count_nonzero(v>v[0]*1e-13)));Q=Q[:,:r]
 print('rank',r,'relative error',np.linalg.norm(H-Q@(Q.T@H))/np.linalg.norm(H),flush=True)
 return Q.reshape(len(S),len(R),r),(Q.T@H).reshape(r,2,45,400),bias
def loads():
 U=power[None,:]*np.exp(.12*G[:,None])
 coh=np.exp(-.12*(162-height)/np.maximum(U,1.))
 base=.5*1.225*24*3.6*U**2
 A=.18*.18*base*coh
 a=.18*.18*base*(1.-coh)
 b=.15*base
 # four combinations of intensity, lift amplitude and phase sin/cos
 f=.30*2*np.pi*clock[1:]+.03*story[:,None]
 p=2*np.pi*.12/24*U[:,:,None]*clock[1:]+.015*story[:,None]
 F=np.stack([a[:,:,None]*np.sin(f),a[:,:,None]*np.cos(f),b[:,:,None]*np.sin(p),b[:,:,None]*np.cos(p)],axis=1)
 return A,F
def prepare():
 Q,H,b=factors()
 A,F=loads()
 B=rfft(basis[:,1:],800)
 Y=rfft(H,800)
 U,d,E=np.linalg.svd(A,full_matrices=False)
 e=np.count_nonzero(d>d[0]*1e-8)
 P=U[:,:e]*d[:e]
 print('rank of turbulence coefficients',e,flush=True)
 Z=np.einsum('jk,abkt->jabt',E[:e],Y)
 lin=irfft(Z[:,:,:,None,:]*B,800)[...,:400].swapaxes(-1,-2).copy()
 det=np.empty((len(G),4,len(H),2,400))
 for i in range(0,len(G),8):
  sl=slice(i,i+8)
  T=rfft(F[sl],800)
  det[sl]=irfft(np.einsum('ijft,abft->ijabt',T,Y),800)[...,:400]
 print(lin.shape,det.shape,flush=True)
 save(L/'operators.npz',Q=Q,b=b,P=P,lin=lin,det=det)
@njit(cache=True)
def weight(x,x0,dx,N,k):
 a=max(0.,min(N-1.,(x-x0)/dx))
 i=max(0,min(int(a)-k//2+1,N-k))
 w=np.ones(k)
 for j in range(k):
  for l in range(k):
   if j!=l:w[j]*=(a-i-l)/(j-l)
 return i,w
@njit(cache=True,fastmath=True)
def coeffs(z,Q,b,P,det):
 n=len(z);nq=Q.shape[2];np1=P.shape[1]
 out=np.zeros((n,np1*nq));means=np.empty((n,2,400))
 for m in range(n):
  i,u=weight(z[m,3],-6.,.5,Q.shape[0],6)
  j,v=weight(z[m,4],-5.,1.,Q.shape[1],6)
  k,w=weight(z[m,0],0.,.025,det.shape[0],4)
  modes=np.zeros(nq);bias=np.zeros(2)
  for f in range(len(u)):
   for g in range(len(v)):
    c=u[f]*v[g]
    for l in range(nq):modes[l]+=c*Q[i+f,j+g,l]
    for l in range(2):bias[l]+=c*b[i+f,j+g,l]
  phi=2*np.pi*(.5+.16*np.tanh(z[m,5]))
  I=min(.45/.18,max(.05/.18,np.exp(.1*z[m,1])));V=min(.45/.15,max(.03/.15,np.exp(.15*z[m,2])))
  uv=np.array([I*np.cos(phi),I*np.sin(phi),V*np.cos(phi),V*np.sin(phi)])
  for j1 in range(np1):
   sw=0.
   for g in range(len(w)):sw+=w[g]*P[k+g,j1]
   for l in range(nq):out[m,j1*nq+l]=sw*I*modes[l]
  for l in range(2):means[m,l,:]=bias[l]
  for a in range(len(w)):
   for h in range(4):
    for l in range(nq):
     c=w[a]*uv[h]*modes[l]
     for f in range(2):
      for j1 in range(400):
       means[m,f,j1]+=c*det[k+a,h,l,f,j1]
 return means,out
@lru_cache(None)
def arrays():
 a=np.load(L/'operators.npz')
 return a['Q'],a['b'],a['P'],a['det'],a['lin'].reshape(-1,25600)
def matrices(z):
 q,b,p,d,l=arrays()
 mu,c=coeffs(z,q,b,p,d)
 return mu,(c@l).reshape(len(z),2,400,32)
