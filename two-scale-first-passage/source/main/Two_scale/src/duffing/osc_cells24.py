"""Shared within-profile sampling for both designs. A normalized discrete intensity chooses
a log-amplitude cell, followed by a continuous draw with a known likelihood ratio."""
from osc_precision23 import *
from osc_measure23 import density,angular_ratio
from math import sqrt,asinh,log,floor
D24=X/'D24'
MESH=512
NG=24
NB=144
DX=4./MESH
CEN=1.5+DX*(np.arange(MESH)+.5)
@njit(cache=True,inline='always')
def interp24(y,g,u):
 n=len(g)
 if u<g[0]:return y[0]+.45*(u-g[0]),NG-1
 if u>=g[-1]:return y[-1]+.45*(u-g[-1]),NG-1
 low=0;high=n-1
 while low+1<high:
  med=(low+high)//2
  if u>=g[med]:low=med
  else:high=med
 s=(u-g[low])/(g[low+1]-g[low])
 a=y[low];b=y[low+1]
 dz=b-a
 left=dz if low==0 else (a-y[low-1])*(g[low+1]-g[low])/(g[low]-g[low-1])
 right=dz if low+2>=n or g[low+2]==g[low+1] else (y[low+2]-b)*(g[low+1]-g[low])/(g[low+2]-g[low+1])
 rough=max(abs(left-dz),abs(right-dz))
 r=0
 if rough>.009:r=1
 if rough>.027:r=2
 if rough>.075:r=3
 if rough>.16:r=4
 if rough>.32:r=5
 r+=6*(s>.16 and s<.84)
 r+=12*(abs(dz)>.065)
 return a+dz*s,r
@njit(cache=True,inline='always')
def identify(y,g,u):
 e,t=interp24(y,g,u)
 a=e+mid[0]-threshold[0];b=e+mid[1]-threshold[1];c=e+mid[2]-threshold[2]
 v=a;k=0
 if abs(v)>abs(b):v=b;k=1
 if abs(v)>abs(c):v=c;k=2
 band=min(NB-1,max(0,int(floor(.5*NB+10.*asinh(v/.004)))))
 return k,band,t
@njit(cache=True)
def learn_cells(y,u,t,g,wt):
 A=np.zeros((3,NB,NG,6))
 for i in range(len(y)):
  for j in range(u.shape[1]):
   a=u[i,j]
   if a<1.5 or a>=5.5:continue
   ctr=1.5+DX*(int((a-1.5)/DX)+.5)
   k,b,r=identify(y[i],g,ctr)
   v,_=interp24(y[i],g,a)
   miss=0.
   for l in range(3):
    if (v+mid[l]>=threshold[l])!=(t[i,j]>=threshold[l]):
     miss+=(nom[k]/(nom[l]*ref0[l]))**2/3.
   W=wt[i,j]/nom[k]
   z=A[k,b,r]
   z[0]+=1.
   z[1]+=miss
   z[2]+=W
   z[3]+=W*miss
   z[4]+=W*sqrt(miss)
   z[5]+=W*W
 return A

def join(seed,n):
 a=[]
 for j in range(n):
  with np.load(D24/f'table_{seed}_{j:03}.npz')as f:
   assert f['keys'].tolist()==fine_keys
   a.append(f['tab'])
 return sum(a)
def density_law(tab,l,floor,back):
 # Empirical Bayes stabilization of the grouped second moment.
 from scipy.ndimage import gaussian_filter1d
 U=gaussian_filter1d(tab,l,axis=2)
 C,R,A,E,G,H=[U[...,k] for k in range(6)]
 z=np.arange(NB)+.5-NB/2
 broad=.25/(1.+(.004*np.sinh(z/10.)/.055)**2)**2
 overall=(R.sum((1,3))+back*broad[None])/(C.sum((1,3))+back)
 marginal=(R.sum(3)+back*overall[:,None,:])/(C.sum(3)+back)
 rp=(R+back*marginal[:,:,:,None])/(C+back)
 raw=(E+rp*back*H/(A+1.e-14))/(A+back*H/(A+1.e-14)+1.e-18)
 score=np.sqrt(.68*rp+.32*raw+floor*broad[None,None,:,None])
 return score
def diagnostic(n):
 train=join(380132,n);dev=join(6417412,n)
 loss=[]
 conf=[]
 for l in [.5,1.,1.5]:
  for tau in [.00001,.0001,.001,.01]:
   for b in [1.,6.,30.,100.]:
    s=density_law(train,l,tau,b)
    R=(s*dev[...,2]).sum((1,2,3))*(dev[...,3]/s).sum((1,2,3))
    loss.append(np.sqrt(R)/(n*4096))
    conf.append([l,tau,b])
 L=np.array(loss);sel=L.argmin(0)
 law=np.stack([density_law(train+dev,*conf[v])[j]for j,v in enumerate(sel)])
 atomic(D24/f'calibration_{n}.npz',keys=fine_keys,laws=law,opts=np.array(conf)[sel],errors=L.min(0))
 for j,key in enumerate(fine_keys):
  A=dev[j,...,2]/(n*4096);E=dev[j,...,3]/(n*4096)
  opt=np.sqrt(A*E).sum()
  print(key,len(grids()[key]),'attainable / train / best',np.round([opt,L[sel[j],j],np.sqrt((A*law[j]).sum()*(E/law[j]).sum())],4),conf[sel[j]],flush=True)
