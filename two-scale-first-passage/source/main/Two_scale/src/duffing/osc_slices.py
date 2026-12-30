"""Broad and local proposals for the hardening oscillator. The amplitude probes do not access HF."""
from osc_pilot import base,d,draw,levels,solve,nom,np,time,sys
from screen import gaussian_parameters
from scipy.special import ndtr,ndtri
P=base/'dev'
ORDER=[0,1]+list(range(3,19))+[2]
def condparam():
 m,h,p,_,_=gaussian_parameters()
 c=h@h.transpose(0,2,1)
 c=np.r_[c,np.eye(19)[None]];m=np.r_[m,np.zeros((1,19))]
 c=c[:,ORDER][:,:,ORDER];m=m[:,ORDER]
 chi=np.linalg.inv(c[:,:-1,:-1])
 dirs=(chi@c[:,:-1,-1:])[:,:,0]
 sd=np.sqrt(c[:,-1,-1]-np.sum(dirs*c[:,:-1,-1],1))
 r=np.log(np.r_[p,.1])-.5*np.linalg.slogdet(c[:,:-1,:-1])[1]
 return m,chi,dirs,sd,r
def initial(z):
 m,chi,v,sd,t=condparam()
 pr=np.zeros(len(z));q=np.zeros(len(z));x=z[:,ORDER[:-1]]
 c=z[:,2]
 norm=np.sum(x*x,1)
 for j in range(len(m)):
  b=x-m[j,:-1]
  u=np.exp(t[j]+.5*(norm-np.sum((b@chi[j])*b,1)))
  a=m[j,-1]+b@v[j]
  pr+=u;q+=u*np.exp(.5*(c*c-((c-a)/sd[j])**2))/sd[j]
 return pr,q/pr
def grids(z,kind):
 # The nonlinear solver is probed only at predeclared inputs in which the random amplitude is replaced.
 r=np.log(np.maximum(np.linalg.norm(z[:,3:],axis=1),1.e-5)/4.)/.45
 grid={'even':np.linspace(1.4,5.9,16),'basic':np.linspace(1.6,5.8,8),'short':np.array([2.55,3.30,4.05,4.80])}[kind]
 return grid[None]-r[:,None]
def functions(z,kind='basic'):
 u=grids(z,kind);a=z.copy();values=[]
 for h in u.T:
  a[:,2]=h
  values.append(solve(a,256))
 return u,np.stack(values,1)

def pilot(j,n=16384,kind='basic'):
 p=P/f'osc{j}.npz'
 f=P/f'oscprobe{j}_{kind}_{n}.npz'
 if f.exists():return
 with np.load(p)as v:z,w,a,y=[v[k][:n] for k in ('z','w','lf','fine')]
 ts=time.time()
 u,res=functions(z,kind)
 q,g=initial(z)
 np.testing.assert_allclose(w*q*g,1.,rtol=1e-10)
 np.savez(f,z=z,w=w,y=y,u=u,res=res,q=q,g=g)
 print(kind,j,round(time.time()-ts,2),flush=True)
