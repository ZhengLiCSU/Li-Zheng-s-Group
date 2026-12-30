from osc_variants import *
import osc_adapt_test as model
import osc_fair as fair
apply_base=model.apply
def levels2(mode=2,stack=1,variant=-1):
 d=json.loads(fair.fpath(mode,stack).read_text())
 t=np.array(d,dtype='O').reshape(3,3,4,4)
 v=np.array([a['train']for a in d]).reshape(t.shape)
 base=np.take_along_axis(t,np.argmin(v,2)[:,:,None,:],2)[:,:,0,:] if variant<0 else t[:,:,variant,:]
 return [base[:,:,j]for j in range(4)]
def use(s,law):
 if 'family'not in law:return apply_base(s,law)
 return fair.calc(np.ascontiguousarray(s),np.array(law['a']),law['multi'],law['kind'],law['cols'],law['boost'],np.empty((law['multi']+1,4,len(s))))
model.apply=use
def sample(job):
 j,mode,stack,extra=job
 vals=levels2(mode,stack)
 plans_l=vals+rulelist(mode)if stack==1 else vals
 d=[ingredients('dev_lf',j*stack+m) for m in range(stack)]
 x,w,k,p,Y=map(np.concatenate,zip(*d))
 v=make_strata(x,w,k)
 truth=(Y[:,None]>=th)
 err=(w[:,None]*(truth-p))/len(w)
 m0=w@truth/len(w);m1=w@p/len(w)
 diag=np.zeros((3,len(plans_l),3))
 cond=np.zeros_like(diag)
 for it,n in enumerate([2048,4096,8192]):
  for a,plan in enumerate(plans_l):
   if extra:
    cond[it,a],diag[it,a]=score_after(plans(v,plan[it],n),err)
   else:
    for (idx,fields),law,h in zip(v,plan[it],amounts(n)):
     pi=probs(fields,law,h)
     diag[it,a]+=(1./pi-1.)@(err[idx]**2)
 return m0,m1,diag,cond
def diagnostic(f,aux,diag,cond,stack=1):
 ref=np.load(X/'oscillator/direct.npz')['p'].mean(0)
 print('bandwidth adaptive single, two, two centres common width, two widths common centre. Then fixed bandwidth versions.')
 for raw in [diag,cond]:
  if not raw.any():continue
  X2=raw.mean(0)/ref**2
  for l in [0,1,16]:
   if l:
    extra=auxiliary('dev_lf',l)
    if l>1:extra=extra.reshape(len(f),stack,3).mean(1)
    new=(aux+extra)/l-aux+f
    B=np.mean((new/ref-1.)**2,0)
   else:B=0.
   y=np.sqrt(X2+B)
   gains=100*(1.-y/y[:,0:1])
   agg=np.sqrt(((X2+B).mean((0,2))))
   print('source',l,'aggregate',np.round(100*agg,4),'rel gain',np.round(100*(1.-agg/agg[0]),2),'min gain',np.round(gains.min((0,2)),2))
   if l==0:print('relative conditional reduction (%)',np.round(gains.transpose((1,0,2)).reshape(y.shape[1],-1),1))
def test(mode,stack,extra,nw):
 jobs=[(j,mode,stack,extra)for j in range(48//stack)]
 with ProcessPoolExecutor(nw)as p:r=list(p.map(sample,jobs))
 f,aux,diag,cond=map(np.stack,zip(*r))
 atomic(ROOT/f'equal{mode}_{stack}_{extra}.npz',f=f,aux=aux,diag=diag,cond=cond)
 diagnostic(f,aux,diag,cond,stack)
