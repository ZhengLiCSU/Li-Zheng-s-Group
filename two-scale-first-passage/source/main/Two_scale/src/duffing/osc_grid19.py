"""Two resolutions of conditional amplitude integration. Development risk estimates.
The random harmonic direction has a common importance marginal. A coarse profile covers
many directions. A nested subset uses a finer profile. Fine-scale residuals are always corrected."""
from osc_profile17 import *
D19=X/'D19'
def read19(res=256,n=12,s=8):
 A=[]
 for j in range(n):
  with np.load(D17/f'grid_1024_64_{s}_{res}_81126_{j}.npz')as f:
   A.append({k:f[k] for k in f.files})
 a={k:(np.concatenate([d[k]for d in A]) if k in ['q','shift','y','med','amp','shape']else A[0][k])for k in A[0]}
 gr=a['grid'];L=gr[0];dx=gr[1]-gr[0]
 i=np.arange(63*s)
 low=L+dx/s*i[None,:]-a['shift'][:,None]
 P=ndtr(-low)-ndtr(-(low+dx/s))
 truth=a['med'][:,:,None]>=th
 w=P/a['q'][:,None];p=ndtr(-(gr[-1]-a['shift']))/a['q']
 labels=truth*1.
 t=np.einsum('ij,ijk->ik',w,labels)+p[:,None]
 a.update(L=L,d=dx,t=t/nom,w=w,y0=np.log(a['y']),v=np.log(a['med']),P=P,truth=truth)
 return a
def nodes(sz,low=0,high=63):
 return np.round(np.linspace(low,high,sz)).astype(int)
def interp(z,j,e):
 # piecewise log-response; outside the knot span, extrapolate with conditional elastic trend.
 sel=np.searchsorted(j,e,side='right')-1
 a=sel.clip(0,len(j)-2)
 r=np.arange(len(z))[:,None]
 x=z[r,j[a]];y=z[r,j[a+1]]
 u=x+(y-x)*(e-j[a])/(j[a+1]-j[a])
 return np.where(sel<0,z[:,:1]+.45*(e-j[0])*(3.85/63.),np.where(sel>=len(j)-1,z[:,-1:]+.45*(e-j[-1])*(3.85/63.),u))if j[0]==0 and j[-1]==63 else np.where(sel<0,z[:,j[0],None]+.45*(e-j[0])*(3.85/63.),np.where(sel>=len(j)-1,z[:,j[-1],None]+.45*(e-j[-1])*(3.85/63.),u))
def cdf(grid,Y,shift,q,delta):
 dx=np.diff(grid)
 l,r=Y[:,:-1],Y[:,1:]
 vals=[]
 for a,b in zip(np.log(th),delta):
  left=l+b>=a;right=r+b>=a
  i,k=np.where(left!=right)
  y=grid[k]-shift[i]+(a-b-l[i,k])*dx[k]/(r[i,k]-l[i,k])
  P=np.bincount(i,np.where(right[i,k],1.,-1.)*ndtr(-y),minlength=len(l))
  P+=(Y[:,0]+b>=a)*ndtr(shift-grid[0])
  P+=(Y[:,-1]+b<a)*ndtr(shift-grid[-1])
  vals.append(P/q)
 return np.column_stack(vals)/nom
def control(a,js):
 j=js.copy()
 Y=a['y0'][:,j];X=a['grid'][j]
 if js[0]!=0:
  X=np.r_[a['grid'][0],X];Y=np.c_[Y[:,0]-.45*(X[1]-X[0]),Y]
 if js[-1]!=63:
  X=np.r_[X,a['grid'][-1]];Y=np.c_[Y,Y[:,-1]+.45*(X[-1]-X[-2])]
 return cdf(X,Y,a['shift'],a['q'],a['delta'])
def update_hist(a,js,dims=170):
 # Discretize relative margins only to estimate feasibility. Retain actual continuous labels.
 num=np.zeros((2,3,dims));mass=num.copy();direct=np.zeros(2)
 n=len(a['q'])
 for mask in range(2):
  for j in range(n//2*mask,n//2*(mask+1),256):
   s=slice(j,min(j+256,n//2*(mask+1)))
   E=(a['amp'][s]+a['shift'][s,None]-a['L'])/a['d']
   Y=interp(a['y0'][s],js,E)
   d=Y[:,:,None]+a['delta']-np.log(th)
   k=abs(d).argmin(2)
   amount=a['w'][s]/(nom[k]*n/2.)
   error=((d>=0)*1.-a['truth'][s])*nom[k,None]/nom
   E=(error**2).mean(2)
   direct[mask]+=(amount*np.sqrt(E)).sum()
   t=np.take_along_axis(d,k[:,:,None],axis=2)[:,:,0]
   ix=np.floor(np.arcsinh(t/.006)*12.+dims/2).astype(int).clip(0,dims-1)
   num[mask]+=np.bincount((k*dims+ix).ravel(),weights=(E*amount).ravel(),minlength=3*dims).reshape(3,dims)
   mass[mask]+=np.bincount((k*dims+ix).ravel(),weights=amount.ravel(),minlength=3*dims).reshape(3,dims)
 return dict(num=num,mass=mass,direct=direct)
def calc(job):
 res,tags,n=job
 a=read19(res,n)
 G=[]
 for j,lo,hi in tags:
  js=nodes(j,lo,hi)
  h=update_hist(a,js)
  g=control(a,js)
  G.append(dict(n=j,js=js,data=g,**h))
  print('fitted',res,j,lo,hi,np.round(h['direct'],3),flush=True)
 return G
