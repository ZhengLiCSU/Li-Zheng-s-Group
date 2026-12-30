"""Design from independent directions. The same anchor and same predicted risk are
available to both comparison arms. The neural anchor uses no second-stage or HF data at runtime."""
from osc_allocation21 import *
from scipy.special import expit
D22=X/'D22'
threshold=np.log(th)
def angular(z):
 # Symmetry-invariant input coefficients and the peak of the forcing envelope at 49 times.
 a=z[:,3:];L=len(a)
 f=np.linspace(.5,2.1,8)[:,None];t=np.linspace(1.,9.,49)[None]
 p=2*np.pi*f*t
 u=a[:,:8]@np.sin(p)+a[:,8:]@np.cos(p)
 v=a[:,:8]@(f*np.cos(p))-a[:,8:]@(f*np.sin(p))
 i,j=np.tril_indices(16)
 xx=np.empty((L,2+3*49+len(i)))
 xx[:,:2]=z[:,:2];xx[:,2:51]=abs(u);xx[:,51:100]=abs(v);xx[:,100:149]=u*v
 xx[:,149:]=a[:,i]*a[:,j]
 return xx
def prepare(job):
 seed,j=job
 pt=D22/f'anchor_{seed}_{j:03d}.npz'
 if pt.exists():return
 f=getdata(seed,j)
 y=f['y'];q=f['q']
 true=truek(f);lf=polar_ctrl(y,KNOTS,q,mid)
 atomic(pt,x=angular(f['z']).astype('f'),t=true,q=q,lf=lf,y=y[:,5:54:2].astype('f'))
def batch(nw):
 with ProcessPoolExecutor(nw)as ex:
  jobs=[(k,j)for k,n in [(380132,48),(1865981,40)]for j in range(n)]
  list(ex.map(prepare,jobs))
def load0(seed,first,last,cols=('x','t','q','lf','y')):
 t={k:[]for k in cols}
 for j in range(first,last):
  with np.load(D22/f'anchor_{seed}_{j:03d}.npz')as f:
   for k in cols:t[k].append(f[k])
 return {k:np.concatenate(v)for k,v in t.items()}
def forecast(b,z,return_y=False):
 x=(z-b['loc'])/b['sd']
 y=x.astype('f')
 for k in range(int(b['layers'])):
  y=y@b[f'w{k}'].T+b[f'b{k}']
  if k+1<int(b['layers']):y*=expit(y)
 pred=y.astype(float)*b['scale']+b['cen']
 return pred
@lru_cache(None)
def get(tag):
 with np.load(D22/(tag+'.npz'))as f:return {k:f[k]for k in f}
def calibrate(field,q):
 val=np.exp(np.minimum(5.,np.maximum(-10.,field[:,:3])))
 return val/q[:,None]
def train(tag,n_epochs,size,nw,seed):
 import torch
 from torch import nn
 torch.set_num_threads(nw)
 torch.set_num_interop_threads(1);torch.manual_seed(seed)
 a=load0(380132,0,48);n=44*4096
 x=a['x'];v=a['t'];q=a['q']
 # predicted crossing amplitude, transformed monotonically
 y=np.log(np.clip(v*q[:,None],np.exp(-10.),np.exp(5.)))
 yy=np.column_stack([y,a['y']])
 loc=x[:n].mean(0);sd=x[:n].std(0).clip(.001)
 cen=yy[:n].mean(0);scale=yy[:n].std(0).clip(.001)
 X0=torch.from_numpy(((x-loc)/sd).astype('f'))
 Y=torch.from_numpy(((yy-cen)/scale).astype('f'))
 net=nn.Sequential(nn.Linear(x.shape[1],size),nn.SiLU(),nn.Linear(size,size),nn.SiLU(),nn.Linear(size,size//2),nn.SiLU(),nn.Linear(size//2,Y.shape[1]))
 opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.005)
 # Boost high physical probabilities. No inverse-density tail labels.
 a0=np.minimum(8.,1.+np.linalg.norm(v,axis=1)*.35)
 a1=np.minimum(4.,1.+np.exp(y/3.))
 wt=torch.from_numpy((a0[:,None]*np.column_stack([a1*2.,np.full((len(a1),Y.shape[1]-3),.18)])).astype('f'))
 start=perf_counter();best=1.e9
 for ep in range(n_epochs):
  if ep in [int(.53*n_epochs),int(.75*n_epochs),int(.9*n_epochs)]:
   for g in opt.param_groups:g['lr']*=.36
  net.train()
  for ix in torch.randperm(n).split(1536):
   opt.zero_grad(set_to_none=True)
   loss=torch.mean(wt[ix]*(net(X0[ix])-Y[ix])**2)
   loss.backward();opt.step()
  if ep==0 or ep%4==3 or ep==n_epochs-1:
   with torch.no_grad():out=net(X0[n:]).numpy()*scale+cen
   est=calibrate(out,q[n:])
   y0=v[n:];risk=(y0-est).std(0);score=np.linalg.norm(risk)
   if score<best:
    best=score
    co=dict(layers=4,loc=loc,sd=sd,cen=cen,scale=scale)
    for i in range(4):
     co['w'+str(i)]=net[2*i].weight.detach().numpy().copy()
     co['b'+str(i)]=net[2*i].bias.detach().numpy().copy()
    np.savez(D22/(tag+'.npz'),**co)
   print(tag,ep,np.round(risk,3),np.round(np.mean((out[:,3:]-yy[n:,3:])**2)**.5,4),round(perf_counter()-start,1),flush=True)
