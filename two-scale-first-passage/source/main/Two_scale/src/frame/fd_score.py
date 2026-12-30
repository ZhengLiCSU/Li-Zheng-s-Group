"""Independent scoring; the run and full-pool estimator are separate computations."""
from fd_data import *
from assessment import moments
from hashlib import sha256
methods=[(0,1,4,'single'),(1,1,4,'two'),(2,1,4,'same'),(3,1,4,'centered'),
         (0,0,4,'single_refit'),(2,2,4,'same_refit'),(3,3,4,'centered_refit'),
         (0,0,3,'one_all'),(2,2,2,'two_locations'),(0,0,0,'fixed_anchor'),(3,3,1,'centered_all'),
         (1,1,3,'control_1'),(1,1,2,'control_tied'),(1,1,0,'control_fixed'),(1,1,1,'control_centered')]
hchecks=['common','two','narrow','wide','half','rms','flat']
def key(source,j,n,stage):
 return [387231,681122,1 if source=='joint' else 2,j,n,stage]
def evalh(z,w,v,f,y,h,u,check):
 def reader(i):return y[i].copy()
 val,session=limited(z,w,v,f,h,u,reader)
 c=session['c'];pi=session['pi']
 idx=session['idx']
 full=(y.max(1)>=1.)
 n=len(w)
 assert len(idx)==h and len(np.unique(idx))==h and np.array_equal(full[idx],session['Y'])
 E=w*((full-c)/n)[:,None]
 truth=w.T@full/n
 np.testing.assert_allclose((val-truth),E[idx].T@(1./pi[idx])-E.sum(0),rtol=1e-9,atol=1.e-14)
 variance=moments(phaseplan(pi,np.arange(n)),E,pi)
 alt=[variance]
 if check:
  for method in hchecks[1:]:
   ch,p,j,_=hplan(z,w,v,f,h,reader,spec=method)
   assert np.array_equal(j,session['init'])and np.array_equal(ch,c)
   alt.append(moments(phaseplan(p,np.arange(n)),E,p))
 return val-truth,variance,np.stack(alt),np.stack([idx,pi[idx],c[idx],full[idx]],1)
def calc(src,j,n,group,phases,verbose=False):
 z,w,v,L,f,y=group
 Y=(y.max(1)>=1.)
 A=(v['peak'].max(1)>=1.)
 out={};audit=[]
 output=[];hist=[];oid=[]
 uq=np.random.default_rng(key(src,j,n,0)).random(phases)
 ur=np.random.default_rng(key(src,j,n,1)).random((phases,len(hs)))
 for b in range(4):
  p=prob(z,w,v,n,b)
  phase=phaseplan(p,np.arange(M))
  errors=[];additional=[];samples=[];hf=[];queried=[]
  for sc,(U,V) in enumerate(zip(uq,ur)):
   I=draw(phase,U)
   assert len(I)==n and np.unique(I).size==n
   W=w[I]*((n/M)/p[I,None])
   Z=z[I];V0=subset(v,I)
   # Responses not in the pilot are unavailable during choice of the inclusion vector.
   g=[evalh(Z,W,V0,f[I],y[I],h,r,b==1) for h,r in zip(hs,V)]
   errors.append(np.array([q[0]for q in g]))
   additional.append(np.array([q[1]for q in g]))
   samples.append(I)
   if b==1:hf.append(np.stack([q[2]for q in g]))
   if not sc:
    sel=np.full((2,64,4),np.nan)
    for ix,q in enumerate(g):
     a=q[3];sel[ix,:len(a)]=a;sel[ix,:len(a),0]=I[a[:,0].astype(int)]
    queried=sel
  if b==1:out['honly']=np.mean(hf,0)
  oid.append(queried)
  audit.append(np.array([np.sum(p==1.),p.min(),p.max(),p.sum(),np.sum(p[Y!=A])]))
  out['b'+str(b)]=(p,phase,np.stack(samples),np.array(errors),np.mean(additional,0))
 stats={}
 for b,ctl,cal,label in methods:
  p,phase,ids,eh,vh=out['b'+str(b)]
  if (ctl,cal)not in stats:
   B,beta=decompose(z,w,v,n,ctl,cal)
   J=projection(w,L,beta)
   full=w*Y[:,None]-B-J
   T=(w*(Y.astype(float)-A.astype(float))[:,None]-J)/M
   stats[ctl,cal]=(full.mean(0),np.var(full,axis=0,ddof=1)/M,T,(w*A[:,None]-B).mean(0),np.max(abs(T),0))
  H,V,T,base,ma=stats[ctl,cal]
  vv,dx,dt=moments(phase,T,p,True)
  assert np.max(abs(dx@dt))<1.e-12
  selected=(T[ids]/p[ids,None]).sum(1)
  yhat=base+selected[:,None,:]+eh
  if verbose:
   for ih,h in enumerate(hs):
    v0=use(z,w,v,n,h,b,cal,uq[0],ur[0,ih],lambda ix:(L[ix],f[ix]),lambda ii:y[ii],custom=decompose(z,w,v,n,ctl,cal))
    assert np.array_equal(v0['indices'],oid[b][ih,:h,0])
    np.testing.assert_allclose(v0['estimate'],yhat[0,ih],rtol=1.e-10,atol=1.e-14)
  output.append(np.stack([np.tile(u,(2,1)) for u in [H,V,vv]]+[vh],axis=1))
  hist.append(yhat)
 return dict(totals=np.stack(output),observed=np.stack(hist),query=np.stack(oid),hf=out['honly'],diag=np.stack(audit))
def target(src,j,r):return R/f'eval_{src}_{r}'/f'pair{j:03}.npz'
def task(job):
 src,j,r=job;archive=target(src,j,r)
 if archive.exists():return j,0.
 st=time.perf_counter()
 group=readsource(src,j)
 pieces=[calc(src,j,n,group,r,verbose=(j==0))for n in ns]
 dt=time.perf_counter()-st
 save(archive,**{a:np.stack([p[a]for p in pieces])for a in pieces[0]},j=j,names=[t[-1] for t in methods],hname=hchecks,
                 starts=r,source=src,seconds=dt,z_hash=sha256(group[0].tobytes()).hexdigest())
 return j,dt
