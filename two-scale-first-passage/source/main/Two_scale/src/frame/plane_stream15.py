"""Equivalent evaluation of the 540-coordinate plane frame.
The element patterns and bandwidths are verified before specializing the loops.
Floating-point operations retain their original order, including the gravity step."""
from generate import *
import plane as p
from numba import njit
@njit(cache=True,fastmath=False)
def sparse_geo(u,idx,H,B,J,e):
 f=np.zeros(552)
 v=np.zeros(552)
 v[:540]=u
 for i in range(len(idx)):
  a=idx[i,0];b=idx[i,3];k=i%9
  x0=v[a];x1=v[a+1];x2=v[a+2];x3=v[b];x4=v[b+1];x5=v[b+2]
  if k==0 or k==3 or k==5 or k==7:
   lin=B[i,1]*x1+B[i,4]*x4
   h0=H[i,0,0]*x0+H[i,0,2]*x2+H[i,0,3]*x3+H[i,0,5]*x5
   h2=H[i,2,0]*x0+H[i,2,2]*x2+H[i,2,3]*x3+H[i,2,5]*x5
   h3=H[i,3,0]*x0+H[i,3,2]*x2+H[i,3,3]*x3+H[i,3,5]*x5
   h5=H[i,5,0]*x0+H[i,5,2]*x2+H[i,5,3]*x3+H[i,5,5]*x5
   d=.5*(h0*x0+h2*x2+h3*x3+h5*x5)
   c=lin+d
   f[a+0]+=J[i]*(c*h0)
   f[a+1]+=J[i]*(d*B[i,1])
   f[a+2]+=J[i]*(c*h2)
   f[b+0]+=J[i]*(c*h3)
   f[b+1]+=J[i]*(d*B[i,4])
   f[b+2]+=J[i]*(c*h5)
  elif k==1 or k==4 or k==6:
   lin=B[i,0]*x0+B[i,3]*x3
   h1=H[i,1,1]*x1+H[i,1,2]*x2+H[i,1,4]*x4+H[i,1,5]*x5
   h2=H[i,2,1]*x1+H[i,2,2]*x2+H[i,2,4]*x4+H[i,2,5]*x5
   h4=H[i,4,1]*x1+H[i,4,2]*x2+H[i,4,4]*x4+H[i,4,5]*x5
   h5=H[i,5,1]*x1+H[i,5,2]*x2+H[i,5,4]*x4+H[i,5,5]*x5
   d=.5*(h1*x1+h2*x2+h4*x4+h5*x5)
   c=lin+d
   f[a+0]+=J[i]*(d*B[i,0])
   f[a+1]+=J[i]*(c*h1)
   f[a+2]+=J[i]*(c*h2)
   f[b+0]+=J[i]*(d*B[i,3])
   f[b+1]+=J[i]*(c*h4)
   f[b+2]+=J[i]*(c*h5)
  else:
   lin=B[i,1]*x1+B[i,4]*x4
   h0=H[i,0,0]*x0+H[i,0,2]*x2+H[i,0,3]*x3+H[i,0,5]*x5
   h1=H[i,1,1]*x1+H[i,1,4]*x4
   h2=H[i,2,0]*x0+H[i,2,2]*x2+H[i,2,3]*x3+H[i,2,5]*x5
   h3=H[i,3,0]*x0+H[i,3,2]*x2+H[i,3,3]*x3+H[i,3,5]*x5
   h4=H[i,4,1]*x1+H[i,4,4]*x4
   h5=H[i,5,0]*x0+H[i,5,2]*x2+H[i,5,3]*x3+H[i,5,5]*x5
   d=.5*(h0*x0+h1*x1+h2*x2+h3*x3+h4*x4+h5*x5)
   c=lin+d
   f[a+0]+=J[i]*(c*h0)
   f[a+1]+=J[i]*(c*h1+d*B[i,1])
   f[a+2]+=J[i]*(c*h2)
   f[b+0]+=J[i]*(c*h3)
   f[b+1]+=J[i]*(c*h4+d*B[i,4])
   f[b+2]+=J[i]*(c*h5)
 return e*f[:540]
@njit(cache=True,fastmath=False)
def mat(M,x):
 v=np.zeros(540)
 xx=np.zeros(568)
 xx[14:554]=x
 for i in range(540):
  j=i+14
  v[i]=M[i,0]*xx[j]+M[i,1]*xx[j-1]+M[i,2]*xx[j-2]+M[i,3]*xx[j-3]+M[i,4]*xx[j-4]+M[i,5]*xx[j-5]+M[i,6]*xx[j-10]+M[i,7]*xx[j-11]+M[i,8]*xx[j-12]+M[i,9]*xx[j-13]+M[i,10]*xx[j-14]+M[i,11]*xx[j+1]+M[i,12]*xx[j+2]+M[i,13]*xx[j+3]+M[i,14]*xx[j+4]+M[i,15]*xx[j+5]+M[i,16]*xx[j+10]+M[i,17]*xx[j+11]+M[i,18]*xx[j+12]+M[i,19]*xx[j+13]+M[i,20]*xx[j+14]
 return v
def wrap(B):
 mask=np.array([1,2,3,4,5,10,11,12,13,14])
 assert B.shape==(540,15)and not B[:,6:10].any()
 T=np.zeros((540,21))
 T[:,0]=B[:,0];T[:,1:11]=B[:,mask]
 for k,r in enumerate(mask):T[:-r,k+11]=B[r:,r]
 return T
@njit(cache=True,fastmath=False)
def direct(L,rhs):
 x=np.zeros(554)
 x[:540]=rhs
 for i in range(540):
  a=x[i]/L[i,0]
  x[i]=a
  x[i+1]-=a*L[i,1]
  x[i+2]-=a*L[i,2]
  x[i+3]-=a*L[i,3]
  x[i+4]-=a*L[i,4]
  x[i+5]-=a*L[i,5]
  x[i+6]-=a*L[i,6]
  x[i+7]-=a*L[i,7]
  x[i+8]-=a*L[i,8]
  x[i+9]-=a*L[i,9]
  x[i+10]-=a*L[i,10]
  x[i+11]-=a*L[i,11]
  x[i+12]-=a*L[i,12]
  x[i+13]-=a*L[i,13]
  x[i+14]-=a*L[i,14]
 for i in range(539,-1,-1):
  x[i]=(x[i]-x[i+1]*L[i,1]-x[i+2]*L[i,2]-x[i+3]*L[i,3]-x[i+4]*L[i,4]-x[i+5]*L[i,5]-x[i+6]*L[i,6]-x[i+7]*L[i,7]-x[i+8]*L[i,8]-x[i+9]*L[i,9]-x[i+10]*L[i,10]-x[i+11]*L[i,11]-x[i+12]*L[i,12]-x[i+13]*L[i,13]-x[i+14]*L[i,14])/L[i,0]
 return x[:540]
@njit(cache=True,fastmath=False)
def advance(L,P,Q,G,idx,H,B,J,e,U0,f0,F,dt,tol,g,b,linear):
 n=F.shape[1];out=np.zeros((45,n))
 w=np.zeros(540);v=w.copy();f1=w.copy();f2=w.copy();itmax=0;tot=0;worst=0.
 out[:,0]=U0[::12]
 for k in range(1,n):
  rhs=mat(P,w)+mat(Q,v)
  for j in range(45):rhs[12*j]+=dt*dt*(b*F[j,k]+(.5+g-2*b)*F[j,k-1]+(.5-g+b)*F[j,max(0,k-2)])
  if linear:
   q=direct(L,rhs)
  else:
   if k>1: rhs-=dt*dt*((.5+g-2*b)*f1+(.5-g+b)*f2)
   x=2*w-v
   for it in range(14):
    f=sparse_geo(x+U0,idx,H,B,J,e)-f0-mat(G,x)
    q=direct(L,rhs-b*dt*dt*f)
    err=np.max(np.abs(q-x))
    if err<tol:break
    x=q
   if (not np.isfinite(err))or err>=tol:raise RuntimeError("Nonlinear step not converged")
   if k==1:f2=np.zeros(540)
   else:f2=f1
   f1=sparse_geo(q+U0,idx,H,B,J,e)-f0-mat(G,q)
   tot+=it+1;itmax=max(itmax,it+1);worst=max(worst,err)
  v=w;w=q
  out[:,k]=w[::12]+U0[::12]
 return out,tot,itmax,worst

from plane import factor,rayleigh,forces,add_geo
class StreamPlane(p.Plane):
 def __init__(self):
  super().__init__()
  idx,H,B,J=self.arr
  assert len(idx)==405 and np.all(idx==idx[:,[0,3]][:,:,None].repeat(3,axis=2).reshape(405,6)+np.tile(np.arange(3),2))
  for i in range(405):
   c=0 if i%9 in [0,3,5,7]else 1 if i%9 in [1,4,6]else 2
   assert np.array_equal(H[i],H[c])and np.array_equal(B[i],B[c])
   ids=[0,2,3,5]if c==0 else [1,2,4,5]if c==1 else [0,1,2,3,4,5]
   E=np.ones((6,6),bool);E[np.ix_(ids,ids)]=False
   if c==2:
    E[np.ix_([0,2,3,5],[1,4])]=True
    E[np.ix_([1,4],[0,2,3,5])]=True
   assert not H[i][E].any()
   assert set(np.flatnonzero(B[i]))==({0,3}if c==1 else{1,4})
 def simulate(self,z,linear=False,dt=.05,tol=1.e-10,extra=False,F=None):
  e=np.exp(.1*z[3]);m=np.exp(.08*z[3])
  u,G=self.gravity(z)
  G*=e;K=e*self.k+G;M=self.m+self.mf*m
  a,beta=rayleigh(z);C=a*M+beta*K
  g=.505;b=.25250625
  L=factor(M+g*dt*C+b*dt**2*K)
  P=2*M+(2*g-1)*dt*C-(.5+g-2*b)*dt**2*K
  Q=-M+(1-g)*dt*C-(.5-g+b)*dt**2*K
  if F is None:
   F=forces(z)[0];F[:,0]=0.
  sol=advance(L,wrap(P),wrap(Q),wrap(G),*self.arr,e,u,add_geo(u,*self.arr,e),F,dt,tol,g,b,linear)
  return sol if extra else sol[0]
