"""Conditional mean controls on two probabilistic scales. Environmental projection
integrates its features analytically under all 12 Gaussian components. Inputs and proxy
probabilities only. The field fit does not evaluate the labels of the nonlinear model."""
from lf_frame import *
from sample_joint import read_design
from marginal import ratio
from unified import MEANS
from scipy.special import ndtr
W17=D/'W17'
def mixture():
 return read_design(D/'outer_law.npz')[0]
def outer_scale(z,w,v):
 g=ratio(z,mixture())
 R=g*w[:,0]*np.exp(-MEANS[0]*(z[:,0]-.5*MEANS[0]))
 return R*v['hit']

def prepare(files):
 data=[dict(np.load(f))for f in files]
 return {k:np.concatenate([v[k]for v in data])for k in data[0]}
def predict(model,z,expect=False):
 p,m,c=mixture()
 w=model['W'];b=model['b']
 x=z[:,:6]@w+b
 if model['activation']=='cos':
  F=np.cos(x)
 elif model['activation']=='gelu':F=x*ndtr(x)
 elif model['activation']=='gauss':F=np.exp(-.5*x*x)
 else:raise KeyError(model['activation'])
 y=F@model['A']+model['a']
 if expect:
  u=m@w+b
  v=np.einsum('bid,id->bd',c@w,w)
  t=u/np.sqrt(1.+v)
  if model['activation']=='cos':Q=np.cos(u)*np.exp(-.5*v)
  elif model['activation']=='gelu':Q=u*ndtr(t)+v/np.sqrt((1.+v)*2.*np.pi)*np.exp(-.5*t*t)
  else:Q=np.exp(-.5*t*t)/np.sqrt(1.+v)
  return y,(p@Q)@model['A']+model['a']
 return y

def fit(activation,dim,steps,train,valid,workers=1,seed=101594):
 import torch
 from torch import nn
 torch.set_num_threads(workers)
 torch.manual_seed(seed)
 t=time.perf_counter()
 files=sorted(W17.glob('fit??.npz'))[:train+valid]
 assert len(files)==train+valid
 data=prepare(files)
 z=data['z']
 n=train*16384
 cen=z[:n].mean(0)
 sd=z[:n].std(0)
 a=data['a'][:,None]
 r=data['t']-data['t'][:n].mean(0)
 T=torch.from_numpy(r.astype('f'))
 A=torch.from_numpy(a.astype('f'))
 V=torch.from_numpy(((z-cen)/sd).astype('f'))
 fc=nn.Linear(6,dim)
 with torch.no_grad():
  if activation=='cos':
   fc.weight[:,0]*=7.
   fc.bias.uniform_(-np.pi,np.pi)
  elif activation=='gauss':
   fc.weight[:,0]*=5.
   fc.bias.uniform_(-1.,1.)
  else:
   fc.weight[:,0]*=2.
 proj=nn.Linear(dim,3)
 def forward(x):
  v=fc(x)
  if activation=='cos':h=torch.cos(v)
  elif activation=='gauss':h=torch.exp(-.5*v*v)
  else:h=nn.functional.gelu(v)
  return proj(h)
 optim=torch.optim.AdamW([*fc.parameters(),*proj.parameters()],lr=.003,weight_decay=.003)
 best=1.e20
 for ep in range(steps):
  if ep in [int(.62*steps),int(.88*steps)]:
   for group in optim.param_groups:group['lr']*=.35
  for k in torch.randperm(n).split(4096):
   pred=forward(V[k])*A[k]
   err=pred-T[k]
   loss=(err*err).mean()
   optim.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_([*fc.parameters(),*proj.parameters()],1.)
   optim.step()
  if ep%5==0 or ep==steps-1:
   with torch.no_grad():
    pred=forward(V[n:])*A[n:]
    delta=pred-T[n:]
    score=float((delta**2).mean())
    if score<best:
     best=score
     w=(fc.weight.detach().numpy().T/sd[:,None]).copy();b=(fc.bias.detach().numpy()-cen@w).copy()
     aa=proj.weight.detach().numpy().T.astype('d')
     md=dict(activation=activation,W=w,b=b,A=aa,a=proj.bias.detach().numpy().astype('d'),seed=seed,step=ep,training=train)
    if not ep%20 or ep==steps-1:
     print(activation,dim,ep,round(time.perf_counter()-t,2),round(100*np.sqrt(score/M),6),round(100*np.sqrt(best/M),6),flush=True)
 y,E=predict(md,z[n:],True)
 C=y*a[n:]-E
 print('primary projection',np.std(r[n:],0),'after',np.std(r[n:]-C,0),'mean',C.mean(0),flush=True)
 save(W17/f'{activation}_{dim}_{steps}_{train}.npz',**md)
