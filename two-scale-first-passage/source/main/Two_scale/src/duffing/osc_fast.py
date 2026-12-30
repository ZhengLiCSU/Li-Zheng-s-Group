"""Streaming execution of the same scalar RK4 recurrences and reporting grid.
The right-hand side, the 5120 integration intervals and all 640 reporting times remain unchanged.
"""
from osc_screen import *
from numba import njit
@njit(cache=True,inline='always',fastmath=False)
def rhs(x,v,k,c,p):
 return p-c*v-k*x*(1.+.70*(x/.055)**2)
@njit(cache=True,inline='always',fastmath=False)
def force(s,c,x,t,j,i):
 a=0.;b=0.
 for l in range(8):
  a=a+s[j,l]*x[l,i]
  b=b+c[j,l]*x[l+8,i]
 return (a+b)*t[j]
@njit(cache=True,fastmath=False)
def kernel(s,co,t,x,k,c,A,h,n,step):
 m=len(A)
 u=np.zeros(m);v=np.zeros(m);peak=np.zeros(m);f=np.empty(m)
 for i in range(m):f[i]=force(s,co,x,t,0,i)*A[i]
 for j in range(n):
  for i in range(m):
   f0=f[i];fm=force(s,co,x,t,2*j+1,i)*A[i];f1=force(s,co,x,t,2*j+2,i)*A[i]
   U=u[i];V=v[i]
   l=rhs(U,V,k[i],c[i],f0)
   a=V+h*l*.5;b=rhs(U+h*V*.5,a,k[i],c[i],fm)
   d=V+h*b*.5;e=rhs(U+h*a*.5,d,k[i],c[i],fm)
   p=V+h*e;q=rhs(U+h*d,p,k[i],c[i],f1)
   u[i]=U+h*(V+2*a+2*d+p)/6.
   v[i]=V+h*(l+2*b+2*e+q)/6.
   f[i]=f1
  if (j+1)%step==0:
   for i in range(m):peak[i]=max(peak[i],abs(u[i]/.055),abs(v[i]/.38))
 return peak
@lru_cache(None)
def base_grid(n):
 physics();from oscillator import knots
 s,c,t=knots(n)
 return np.ascontiguousarray(s.T),np.ascontiguousarray(c.T),np.ascontiguousarray(t)
def solve(z,n=5120,bs=256):
 s,c,t=base_grid(n)
 k=(2*np.pi*1.1)**2*np.exp(.12*z[:,0]);C=2*.04*2*np.pi*1.1*np.exp(.15*z[:,1]);A=.35*np.exp(.45*z[:,2])
 return np.concatenate([kernel(s,c,t,np.ascontiguousarray(z[i:i+bs,3:].T),k[i:i+bs],C[i:i+bs],A[i:i+bs],10./n,n,max(1,n//640))for i in range(0,len(z),bs)])
def test():
 z=np.load(loc('dev_lf',0))['z'][:8192]
 solve(z[:256]);physics().solve(z[:256])
 for n in (5120,640,256):
  t=perf_counter();a=physics().solve(z,n);s=perf_counter()-t
  for b in (128,256,512):
   t=perf_counter();y=solve(z,n,bs=b);u=perf_counter()-t
   print(n,b,'seconds',np.round([s,u,s/u],4),'max delta',np.max(abs(a-y)),'events differ',np.sum((a[:,None]>=th)!=(y[:,None]>=th)),flush=True)
