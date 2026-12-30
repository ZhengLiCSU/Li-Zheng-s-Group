"""Design a direction-specific amplitude mesh with a continuous local error correction.
Complete sample amplitudes and HF data from the independent paired study are not used."""
from osc_branch29 import *
import json
from osc_compete26 import static26
from scipy.ndimage import gaussian_filter1d
from time import perf_counter
@njit(cache=True)
def refine29(Y,G,n,tau,damping,power,rule,dm):
 # Cost for spacing delta behaves proportionally to integral of a(s)*delta^p
 # under a local model. Hölder gives the continuous optimal point density
 # as a(s)^(1/(1+p)). Coarse points remain part of the refined control.
 K=G.shape[1]
 new=np.empty((len(Y),n))
 ZZ=np.empty(K+2);ZZ[0]=1.5;ZZ[-1]=5.5
 A=np.empty(K+2)
 out=np.empty(K+1)
 count=np.empty(K+1,dtype=np.int64)
 w=np.empty(M28)
 Z=np.empty(M28+1)
 h=4./M28;Z[0]=0.
 for r in range(len(Y)):
  ZZ[1:K+1]=G[r]
  A[0]=Y[r,0]-.45*(G[r,0]-1.5)
  A[-1]=Y[r,-1]+.45*(5.5-G[r,-1])
  A[1:K+1]=Y[r]
  j=0
  for i in range(M28):
   s=1.5+(i+.5)*h
   while s>ZZ[j+1]:j+=1
   gap=ZZ[j+1]-ZZ[j];u=(s-ZZ[j])/gap
   y=A[j]+u*(A[j+1]-A[j])
   # Roughness in the coarse log-peak profile.
   dr=A[j+1]-A[j];rr=abs(dr-.45*gap)
   if j>0 and ZZ[j]>ZZ[j-1]:rr=max(rr,abs(dr-(A[j]-A[j-1])*gap/(ZZ[j]-ZZ[j-1])))
   if j<K and ZZ[j+2]>ZZ[j+1]:rr=max(rr,abs(dr-(A[j+2]-A[j+1])*gap/(ZZ[j+2]-ZZ[j+1])))
   sd=tau*(.012+.12*gap+.17*rr)
   if j==0 or j==K:sd=tau*(.034+.22*min(.6,abs(s-ZZ[K]if j==K else s-ZZ[1])))
   grade=0.
   for f in range(3):
    a=abs(y+mid[f]-threshold[f])
    x=a/sd
    if rule==0:p=1./(1.+x*x)**2
    elif rule==1:p=np.exp(-x)
    elif rule==2:p=np.exp(-.5*x*x)
    else:p=1./(1.+x*x)
    grade+=p/(nom[f]*ref0[f])
   cost=dm[i]*grade/max(sd,.02)
   w[i]=(damping+cost)**power
   Z[i+1]=Z[i]+w[i]
  for j in range(K+1):
   out[j]=Z[int(round((ZZ[j+1]-1.5)/h))]-Z[int(round((ZZ[j]-1.5)/h))]
   count[j]=0
  for r0 in range(n):
   best=-1.;pick=0
   for j in range(K+1):
    t=count[j]+(1. if j>0 and j<K else .50)
    reward=out[j]/pow(1./(t**-2.-(t+1.)**-2.),1./3.)
    if reward>best:best=reward;pick=j
   count[pick]+=1
  p0=0
  for j in range(K+1):
   n0=count[j]
   left=int(round((ZZ[j]-1.5)/h))
   ix=left
   for k in range(n0):
    gap=(k+1.)/(n0+1.) if not(j==0 or j==K) else (k+(.5 if j==0 else 1.))/(n0+.5)
    t=Z[left]+out[j]*gap
    while ix<M28-1 and Z[ix+1]<t:ix+=1
    new[r,p0]=1.5+h*(ix+(t-Z[ix])/w[ix])
    p0+=1
  assert p0==n
 return new

def single_grid(v,q,k,r):
 # A-priori orientation dependent, one resolution throughout a direction.
 a=centers29(v,q,0)
 l=[.30,.50,.65][r]
 c=(a[:,0]+a[:,2])/2.
 w=((a[:,2]-a[:,0])/2.+l).clip(.5,1.95)
 c=np.clip(c,1.5+w,5.5-w)
 return c[:,None]+w[:,None]*np.linspace(-1.,1.,k)
def stage29(z,y,ic,k,mode):
 G=KNOTS[ic]
 extra=refine29(y,G,k,*CFG[mode],density(U28))
 B=response_batch(z,extra)
 grid=np.column_stack([G,extra])
 both=np.column_stack([y,np.log(B)])
 rank=np.argsort(grid,axis=1)
 xx=np.take_along_axis(grid,rank,axis=1)
 assert np.diff(xx,axis=1).min()>1.e-8
 return np.take_along_axis(both,rank,axis=1),xx
