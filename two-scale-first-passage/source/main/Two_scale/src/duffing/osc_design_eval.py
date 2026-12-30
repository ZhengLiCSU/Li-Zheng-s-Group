"""Independent evaluation of unequal-probability selection.
One root seed defines one entire physical pool. Stage-wise integration follows the
tower property; HF outputs on unselected inputs are used only in score_after().
"""
from osc_opt import *
from osc_gold import path
from design import allocation,phaseplan,draw
from assessment import moments
from threshold_rule import osc_spec,evaluate
from dataclasses import dataclass
@lru_cache(None)
def load_rules():
 V=np.load(W/'alloc.npz')['v']
 raw=V[:,:,:,:7]
 a=np.argmin(V[:,:,::2,7:].sum(3),axis=2)*2;b=np.argmin(V[:,:,1::2,7:].sum(3),axis=2)*2+1
 a1=np.take_along_axis(raw,a[:,:,None,None],axis=2)
 b1=np.take_along_axis(raw,b[:,:,None,None],axis=2)
 return np.concatenate([raw,a1,b1],axis=2)
def setup(z,w,lf,j):
 d,p,k=features(lf)
 v=[]
 for r in range(3):
  ii=np.flatnonzero(k==r)
  # The natural order is independent of the scores. Additional random permutations
  # are reserved for integration of the finite-design variance.
  v.append((ii,d[ii],w[ii]/nom[r]))
 return p,v
def make(v,n,arm,param=None):
 j=[2048,4096,8192].index(n)
 par=(load_rules()if param is None else param)[j,:,arm]
 plans=[]
 for k,((ii,d,q),r) in enumerate(zip(v,par)):
  raw=q*rankscore(d,r)
  prob=allocation(raw,amounts(n)[k],r[-1])
  assert np.min(prob)>0 and abs(prob.sum()-amounts(n)[k])<1.e-7
  a=phaseplan(prob,np.arange(len(ii)))
  plans.append((ii,prob,a))
 return plans
def select(plans,U,w):
 a=[];b=[]
 for u,(ii,prob,plan) in zip(U,plans):
  ids=draw(plan,u)
  a.append(ii[ids]);b.append(prob[ids])
 idx=np.concatenate(a);pri=np.concatenate(b)
 perm=np.argsort(idx)
 idx=idx[perm]
 assert np.min(np.diff(idx))>0
 return idx,w[idx]*(len(idx)/len(w))/pri[perm]
def score_after(plans,resid,permutations=0,seed=123):
 cond=np.zeros(3);diag=np.zeros(3)
 for k,(index,p,a)in enumerate(plans):
  E=resid[index]
  d=(1./p-1.)@(E**2)
  diag+=d
  val=moments(a,E,p)
  for j in range(permutations):
   rng=np.random.default_rng([seed,k,j,211])
   val+=moments(phaseplan(p,rng.permutation(len(index))),E,p)
  cond+=val/(permutations+1)
 return cond,diag
def hf_one(fine,lf,nn,subs,iw,prior,truth,h,method,u):
 # Selection depends only on the cheaper response fields plus the first six observed labels.
 z=osc_spec(lf[subs],nn[subs],fine[subs])
 return evaluate(iw,th,nom,z,h,np.array([],int),u,method,truth[subs])
def evidence(j,key,arms=(0,1,6,7),phase_reps=1,methods=('rms',),full=False):
 d=np.load(loc(key,j));g=np.load(path(key,j))
 assert np.array_equal(d['seed'],g['seed'])
 w=d['w'];lf=d['lf'];fine=d['fine'];Y=g['y']
 nseed=int(g['seed'][1])
 p,v=setup(None,w,lf,j)
 F=Y[:,None]>=th
 pop=w@F/TICK
 res=w[:,None]*(F-p)/TICK
 C=w@p/TICK
 RV=[];VV=[];LI=[]
 for n in (2048,4096,8192):
  vs=[];ms=[];st=[]
  for arm in arms:
   plan=make(v,n,arm)
   cond,diag=score_after(plan,res)
   vrow=[];srow=[]
   for r in range(phase_reps):
    U=np.random.default_rng([j,nseed,n,r,8301]).random(3)
    idx,iw=select(plan,U,w)
    assert len(idx)==n
    offs=C-iw@p[idx]/n
    mu=iw@F[idx]/n+offs
    vsrt=[];info=[]
    for h in [32,64]:
     a=np.random.default_rng([j,nseed,n,h,r,7324]).random()
     vlocal=[];loss=[]
     for method in methods:
      out=hf_one(fine,lf,lf,idx,iw,p,Y,h,method,a)
      assert np.max(abs(out['full']+offs-mu))<1.e-15
      vlocal.append([out['answer']+offs,out['var'],out['full']+offs,out['mis'],out['hit']if 'hit'in out else out['corrected']])
      loss.append([out['minpi'],out['n_guard'],np.max(out['max_err']/nom),np.sum(out['err5'])])
     vsrt.append(vlocal);info.append(loss)
    vrow.append(vsrt);srow.append(info)
   vs.append(np.stack([cond,diag]));ms.append(vrow);st.append(srow)
  RV.append(vs);VV.append(ms);LI.append(st)
 return dict(pop=pop,cond=np.array(RV),tr=np.array(VV),audit=np.array(LI),j=j)
def dev(j):
 t=perf_counter();z=evidence(j,'dev_lf',arms=(0,1,6,7),phase_reps=3,methods=('rms','blend'))
 print(j,'seconds',round(perf_counter()-t,2),flush=True)
 return z
def summarize(x,ref,method=0):
 a=x['tr'][:,:,:,:,: ,method]
 p=x['pop']
 rms=100*np.sqrt(np.mean((p/ref-1.)**2,0))
 c=x['cond'][:,:,:,0,:]
 s=a[...,1,:].mean(3)
 var0=(p/ref-1.)**2
 evt=(np.mean(c,axis=0)/ref**2)
 obs=s.mean(0)/ref**2
 sqr=(evt[:,:,None,:]+obs+var0.mean(0)[None,None,None,:])
 y=100*np.sqrt(sqr)
 print('full HF RMS%',rms.round(3),'I',np.round(100*np.sqrt(evt),4),'HF conditional',np.round(100*np.sqrt(obs.mean((0,2))),3),flush=True)
 ga=100*(1.-y[:,1::2]/y[:,::2])
 for i in range(ga.shape[1]):print('gains',i,ga[:,i].reshape(-1,3).round(3),'aggregate',round(100*(1-np.sqrt(np.mean(sqr[:,2*i+1])/np.mean(sqr[:,2*i]))),4),flush=True)
 print('HF fraction', (np.mean(obs,axis=(0,2,3))/np.mean(sqr,axis=(0,2,3))).round(5))
 print('nonpositive',np.sum(a[...,0,:]<=0),flush=True)
def collect(v):return {k:np.stack([t[k]for t in v])for k in v[0]}
def approx_ref():
 return np.vstack([np.load(p)['p'] for p in sorted((X/'oscillator/direct_reference').glob('block*.npz'))]).mean(0)
