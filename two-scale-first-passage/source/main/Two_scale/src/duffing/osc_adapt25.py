"""Broad conditional coverage and local resolution of the active amplitude intervals.
Refinement uses the pre-existing coarse profile only. All rules have a deterministic cost."""
from osc_cells24 import *
D25=X/'D25'
@njit(cache=True)
def adaptive(y,ig,extra,prior,h,floor0,method):
 # Choose from the measured discrete LF amplitudes by a weighted space-filling criterion.
 m,k=y.shape;n=k+extra
 idx=np.empty((m,n),np.int64)
 known=np.zeros(65,np.bool_)
 raw=np.empty(65)
 dist0=np.empty(65)
 for i in range(m):
  for j in range(65):known[j]=False
  for j in ig:known[j]=True
  for j in range(65):
   if known[j]:
    raw[j]=0.;dist0[j]=0.
    continue
   t=0
   while t<k and ig[t]<j:t+=1
   if t==0:
    gap=ig[0]-j;v=y[i,0]-gap*.45/16.
    unc=.018+.020*gap
    u=y[i,0]
   elif t==k:
    gap=j-ig[-1];v=y[i,-1]+gap*.45/16.
    unc=.018+.015*gap
    u=y[i,-1]
   else:
    a=t-1;b=t
    gap=min(j-ig[a],ig[b]-j)
    f=(j-ig[a])/(ig[b]-ig[a])
    v=y[i,a]*(1.-f)+y[i,b]*f
    slope=y[i,b]-y[i,a]
    r=abs(slope)
    if a>=1:r=max(r,abs(slope-(y[i,a]-y[i,a-1])))
    if b+1<k:r=max(r,abs(slope-(y[i,b+1]-y[i,b])))
    unc=.012+.004*(ig[b]-ig[a])+.12*r
    u=y[i,a]if f<.5 else y[i,b]
   score=0.
   for a in range(3):
    d=abs(v+mid[a]-threshold[a])
    z=d/max(.015,h*unc)
    if method==0:r=1./(1.+z*z)
    elif method==1:r=np.exp(-z)
    elif method==2:r=np.exp(-.5*z*z)
    else:r=1./(1.+z*z)**2
    score+=r/nom[a]
   risk=prior[j]*score/unc
   raw[j]=(floor0+risk)**.5
   dist0[j]=float(gap)
   if j==0 or j==64:raw[j]*=10.
  for a in range(extra):
   best=-1.;q=-1
   for j in range(65):
    score=dist0[j]*raw[j]
    if score>best:best=score;q=j
   known[q]=True
   for j in range(65):dist0[j]=min(dist0[j],abs(j-q))
  t=0
  for j in range(65):
   if known[j]:idx[i,t]=j;t+=1
  if t!=n:raise AssertionError('invalid refinement')
 return idx
def parameters():
 return [(h,floor0,m) for h,floor0,m in [(1.,.05,1),(.65,.1,1),(1.,.35,2),(1.5,.15,2),(.9,.015,2),(1.,.05,3),(1.,1.,1),(1.,5.,1)]]
def adapt25(Y,ix,extra,version):
 h,p,m=parameters()[version]
 return adaptive(Y,ix,extra,density(KNOTS),h,p,m)
@njit(cache=True)
def flexible(y,grid,u,t,wt):
 A=np.zeros((3,NB,NG,6))
 for i in range(len(y)):
  for j in range(u.shape[1]):
   a=u[i,j]
   if a<1.5 or a>=5.5:continue
   ctr=1.5+DX*(int((a-1.5)/DX)+.5)
   k,b,r=identify(y[i],grid[i],ctr)
   v,_=interp24(y[i],grid[i],a)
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
def study(job):
 seed,j,cost,versions,mode=job
 out=D25/f'scan{mode}_{seed}_{j:03d}.npz'
 if out.exists():return
 d=getdata(seed,j)
 q=angular_ratio(d['z'])
 weight=density(d['u'])*.0625/q[:,None]
 sequence=[];values=[]
 for k,extra in cost:
  ix=grids()[k]
  for v in versions:
   g=adapt25(np.ascontiguousarray(d['y'][:,ix]),ix,extra,v)
   y=np.take_along_axis(d['y'],g,axis=1)
   h=flexible(y,KNOTS[g],d['u'],d['med'],weight)
   values.append(h);sequence.append((k,extra,v))
 atomic(out,tab=np.stack(values),seq=sequence)
