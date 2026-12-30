"""Pilot regression for the whole first-passage contribution, separated from conditional residuals.
The estimated risk includes the stage preceding the expensive response selection."""
from osc_law22 import *
ref0=np.array([1.04,.88,.96])
def fields(a,z):
 pred0=forecast(a,z)
 log=pred0[:,:3]
 b=np.exp(np.clip(log,-10.,5.))
 return b,pred0[:,3:]
def proxies(d,tag,j):
 f=np.load(D22/f'anchor_{d}_{j:03d}.npz')
 a=get(tag)
 b,y=fields(a,f['x']);q=f['q'];t=f['t'];z=np.load(D21/f'lf_256_{d}_{j:04d}.npz')['y']
 return b/q[:,None]/ref0,y,q,t/ref0,np.log(z)
def compose(a,b,y,q):
 # Physical-amplitude conditional envelope and smooth functions of predicted powers
 norm=np.linalg.norm(a,axis=1)
 n0=np.linalg.norm(b,axis=1)
 return np.stack([a,b,np.sqrt(np.maximum(0,a*b)),a/(norm[:,None]+.5),
                 a/(n0[:,None]+.5),b/(n0[:,None]+.5),b/(norm[:,None]+.5)],1)
def gram_fit(x,y,alpha):
 co=[]
 for k in range(3):
  w=x[:,:,k]
  G=w.T@(w/alpha[:,None]);r=w.T@(y[:,k]/alpha)
  co.append(np.linalg.solve(G+.001*np.diag(np.diag(G)),r))
 return np.column_stack(co)
def scores(a,q,x):
 d=np.sqrt(np.mean(a*a,1))
 if x==0:return np.ones(len(d))
 if x>0:r=(d+.04)**x
 else:r=(d+.04)**.72/np.maximum(q,.01)**(-x)
 return .08+.92*r/r.mean()
def signals(tag,src,first,last,k=0):
 a,y,q,t,f=[np.concatenate(h)for h in zip(*[proxies(src,tag,j)for j in range(first,last)])]
 v=np.stack([a,np.sqrt(a),a*np.tanh(np.log(q[:,None])),a/(np.linalg.norm(a,axis=1,keepdims=True)+.7),a*(np.log(a+.01)+2.)],1)
 return dict(b=a,y=f,q=q,true=t,network=y,v=v)
def onefit(a,opt=None):
 B=a['b'];V=a['v'];t=a['true']
 if opt is None:
  grid=[0.,.25,.5,.6,.7,.8,.9,1.,1.2,-.25,-.5]
  best=np.inf
  for x in grid:
   alpha=scores(B,a['q'],x)
   coef=gram_fit(V,t,alpha)
   d=t-np.einsum('ibk,bk->ik',V,coef)
   loss=(np.mean(d*d,1)/alpha).mean()
   if loss<best:best=loss;opt=(x,coef)
 x,coef=opt
 alpha=scores(B,a['q'],x)
 anchor=np.einsum('ibk,bk->ik',V,coef)
 early=t-anchor
 risk=np.mean(rel(early)/alpha)-rel(np.mean(early,0))
 return opt,alpha,anchor,risk
def calc(z):
 tag,src,first,last,which=z
 d=signals(tag,src,first,last)
 if which==0:
  opt,alpha,anchor,r=onefit(d)
  np.savez(D22/f'prem_{tag}.npz',x=opt[0],b=opt[1])
 else:
  a=np.load(D22/f'prem_{tag}.npz')
  opt,alpha,anchor,r=onefit(d,(float(a['x']),a['b']))
 c0=np.linalg.norm(d['true'].std(0))**2/3.
 print(tag,src,'base',c0,'power',opt[0],'anchor risk',r,flush=True)
 G=grids()
 v=d['true']
 rho=[]
 for ix in G:
  coarse=pred(d,ix)/ref0
  X0=compose(coarse,d['b'],d['network'],d['q'])
  if which==0:B=gram_fit(X0,v,alpha)
  else:B=np.load(D22/f'coefs_{tag}.npz')['beta'][len(rho)]
  fit=np.einsum('ibk,bk->ik',X0,B)
  loss=rel(v-fit)/alpha
  rho.append((B,loss.mean()-rel(np.mean(v-fit,0))))
 beta=np.stack([z[0]for z in rho])
 if which==0:np.savez(D22/f'coefs_{tag}.npz',beta=beta)
 return np.array([z[1]for z in rho]),r,c0
