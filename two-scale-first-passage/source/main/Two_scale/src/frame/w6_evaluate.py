"""Paired equal-budget ablation. Integrate the actual systematic designs; no fitting."""
from joint_deploy import *
from assessment import moments
from hashlib import sha256
from concurrent.futures import as_completed,ProcessPoolExecutor
from holdout_cache import readsource
from pathlib import Path
root=D/'W6'
def phases(j,n,k):
 return np.random.default_rng([60822731,4687739,498,j,n]).random((k,3))
def score(group,j,n,h,starts,verbose=False,arms=None):
 if arms is None:arms=CNAMES
 z,w,v,L,F,y=group
 u=phases(j,n,starts)[:,[0,1+hs.index(h)]]
 d=plan(z,w,v,n);Y=(y.max(1)>=1.)
 X=w*Y[:,None]-d['B']-projection(w,L,d['b'])
 T=(w*(Y-d['S'])[:,None]-projection(w,L-d['j'],d['b']))/M
 full=X.mean(0);ref=X.var(0,ddof=1)/M
 np.testing.assert_allclose(T.sum(0)+d['base'],full,rtol=1.e-12,atol=1.e-16)
 totals=[];observed=[];query=[];details=[];averages=[]
 for cm in arms:
  r=candidate(z,w,v,n,h,d,cm)
  assert np.all((r>0.)&(r<=1.)) and abs(r.sum()-n)<1.e-7
  stage=phaseplan(r,np.arange(M))
  cv,dx,vv=moments(stage,T,r,True)
  assert np.max(abs(dx@vv))<1.e-12
  vals=[];variances=[];av=[];pilots=[]
  for k,(s,t)in enumerate(u):
   I=draw(stage,s)
   assert len(I)==n
   W=w[I]*(n/M)/r[I,None]
   state=state0(z[I],W,subset(v,I),F[I],d['m'][I],d['s'][I],lambda i:y[I[i]],h)
   pilot=state['pilot'];pilots.append(len(pilot))
   YI=Y[I]
   g=d['base']+(T[I]/r[I,None]).sum(0)
   last=[];error=[];alt=[]
   for l,(c,pi) in enumerate(select_h(state,h,[0,1])):
    assert np.all(pi[pilot]==1.) and abs(pi.sum()-h)<1.e-7
    E=W*((YI-c)/n)[:,None];ph=phaseplan(pi,np.arange(n))
    delta=moments(ph,E,pi)
    ii=draw(ph,t)
    assert len(ii)==h
    rerr=(E[ii]/pi[ii,None]).sum(0)-E.sum(0)
    answer=g+rerr
    error.append(delta);last.append(answer)
    if not k:
     used=np.r_[pilot,np.setdiff1d(ii,pilot)]
     assert len(np.unique(used))==h
     tab=np.zeros((64,5));tab[:h]=np.stack([I[used],r[I[used]],pi[used],c[used],YI[used]],1)
     alt.append(tab)
     if verbose:
      online,receipt=deploy(z,w,v,n,h,cm,HNAMES[l],u[0],lambda a:(L[a],F[a]),lambda a:y[a],True)
      np.testing.assert_allclose(online,answer,rtol=1.e-11,atol=1.e-15)
      np.testing.assert_array_equal(receipt['indices'],I[used])
   if not k:query.append(np.stack(alt))
   av.append(g)
   vals.append(last);variances.append(error)
  guard=protect(z,w,v['peak'])
  S=np.array([r.min(),r.sum(),np.sum(r==1.),guard.sum(),min(pilots),max(pilots),np.mean(pilots)])
  details.append(S)
  totals.append(np.stack([np.stack([full,ref,cv,item])for item in np.mean(variances,axis=0)]))
  observed.append(np.swapaxes(vals,0,1))
  averages.append(np.array(av))
 return dict(totals=np.array(totals),observed=np.array(observed),input_estimate=np.array(averages),query=np.array(query),diag=np.array(details))
def trial(job):
 src,j,starts,fast=job
 path=root/f'{src}_{starts}'/f'group{j:03}.npz'
 if path.exists():return j,0.
 t=time.monotonic()
 g=readsource(src,j)
 r=[score(g,j,n,h,starts,j==0 or fast) for n in ns for h in hs]
 dt=time.monotonic()-t
 path.parent.mkdir(exist_ok=True)
 save(path,index=j,starts=starts,source=src,seconds=dt,z_digest=sha256(g[0].tobytes()).hexdigest(),candidate=CNAMES,last=HNAMES,**{k:np.stack([a[k] for a in r])for k in r[0]})
 return j,dt
def pool(src,nw,a,b,starts):
 jobs=[]
 for j in range(a,b):
  if (root/f'{src}_{starts}'/f'group{j:03}.npz').exists():continue
  if src=='joint' and not all((R/'holdout'/f'f{k:04}.npz').exists()for k in (2*j,2*j+1)):continue
  jobs.append((src,j,starts,False))
 print('ready',len(jobs),flush=True);t=time.monotonic()
 with ProcessPoolExecutor(nw)as ex:
  for ix,f in enumerate(as_completed([ex.submit(trial,job)for job in jobs]),1):
   j,dt=f.result();print(ix,len(jobs),j,round(dt,1),round(time.monotonic()-t),flush=True)
