"""Additional paired nonlinear-frame evaluation with a fitted background."""
from fd_data import *
from fd_score import key,moments,sha256
import f5_floor as law
q=law.dest
specs=[(0,True,'single'),(1,True,'two'),(2,True,'same'),(3,True,'centered'),(0,False,'single_floor'),(1,False,'two_floor')]
@lru_cache(None)
def fit(n):
 pool=json.loads((q/f'cal{n}.json').read_text())
 assert len(pool)==18
 return [min([t for t in pool if t['fam']==fam and t['flat']==bg],key=lambda z:z['full_loss'])for fam,bg,s in specs]
def rho(z,w,v,n,b):
 a=fit(n)[b]
 return law.density(z,w,v['peak'],v['obs'].sum(1),v['exp'].sum(1),n,None,a)
def control(z,w,v,f,h,reader):
 state=setup(z,w,f[:,:,0],f,v,h,reader,fit='linear')
 c=union(state['mt'],state['st']*.5)
 p=union(state['mt'],state['st']*.65)
 score=state['norm']*np.sqrt(np.maximum(0.,p*(1-p)+(p-c)**2))
 avail=np.ones(len(w),dtype=bool);avail[state['j']]=False
 pi=np.ones(len(w));pi[avail]=allocation(score[avail],h-len(state['j']),.02)
 return c,pi,state['j'],state['obs'].max(1)>=0.
def ask(z,w,v,f,h,u,read):
 seen=[]
 def guarded(i):
  if len(seen)==h or i in seen:raise RuntimeError('duplicate or excess HF request')
  seen.append(i)
  return read(i)
 c,pi,init,a=control(z,w,v,f,h,guarded)
 extra=np.setdiff1d(stages(pi,u),init)
 y=np.r_[a,np.array([np.max(guarded(j))>=1. for j in extra],bool)]
 assert len(seen)==h and pi.min()>0. and abs(pi.sum()-h)<1.e-8
 seen=np.array(seen,dtype=int)
 return estimate(w,c,pi,seen,y),c,pi,seen
def execute(z,w,v,n,h,b,u,r,lf,hf):
 p=rho(z,w,v,n,b);I=stages(p,u)
 A=1.*(v['peak'].max(1)>=1.)
 B,beta=decompose(z,w,v,n,1,4)
 W=w[I]*((n/M)/p[I,None])
 L,F=lf(I)
 a,c,t,hits=ask(z[I],W,subset(v,I),F,h,r,lambda i:hf(int(I[i])))
 value=(w.T@A)/M-B.mean(0)+a-(W.T@A[I])/n-projection(W,L,beta).mean(0)
 return value,I,I[hits],t[hits]
def query(z,w,v,f,y,h,u):
 a,c,pi,asked=ask(z,w,v,f,h,u,lambda i:y[i])
 Y=y.max(1)>=1.
 E=w*((Y-c)/len(w))[:,None]
 s=moments(phaseplan(pi,np.arange(len(w))),E,pi)
 return a-w.T@Y/len(w),s,asked
def calc(src,j,n,group,reps):
 z,w,v,L,F,y=group
 A=1.*(v['peak'].max(1)>=1.)
 Y=1.*(y.max(1)>=1.)
 B,beta=decompose(z,w,v,n,1,4)
 J=projection(w,L,beta)
 full=w*Y[:,None]-B-J
 T=(w*(Y-A)[:,None]-J)/M
 start=(w.T@A)/M-B.mean(0)
 H=full.mean(0);V=full.var(0,ddof=1)/M
 np.testing.assert_allclose(start+T.sum(0),H,rtol=1.e-10,atol=1.e-15)
 uq=np.random.default_rng(key(src,j,n,0)).random(reps)
 ur=np.random.default_rng(key(src,j,n,1)).random((reps,len(hs)))
 summary=[];actual=[];tickets=[]
 for b in range(len(specs)):
  p=rho(z,w,v,n,b);phase=phaseplan(p,np.arange(M))
  C=moments(phase,T,p)
  vhs=[];rows=[];ids=np.full((len(hs),max(hs)),-1,int)
  for s,(u,r) in enumerate(zip(uq,ur)):
   i=draw(phase,u)
   assert len(i)==len(np.unique(i))==n
   W=w[i]*((n/M)/p[i,None])
   Z=z[i];v0=subset(v,i);f=F[i];Y0=y[i]
   selected=start+(T[i]/p[i,None]).sum(0)
   track=[query(Z,W,v0,f,Y0,h,u0)for h,u0 in zip(hs,r)]
   result=np.stack([selected+a[0] for a in track])
   vhs.append(np.stack([a[1] for a in track]))
   rows.append(result)
   if s==0:
    for k,h in enumerate(hs):
     ids[k,:h]=i[track[k][2]]
     if j==0:
      est,L0,H0,pi=execute(z,w,v,n,h,b,u,r[k],lambda ix:(L[ix],F[ix]),lambda x:y[x])
      np.testing.assert_array_equal(L0,i);np.testing.assert_array_equal(H0,ids[k,:h])
      np.testing.assert_allclose(est,result[k],atol=1.e-15,rtol=1.e-11)
  tickets.append(ids)
  summary.append(np.stack([np.tile(t,(2,1))for t in [H,V,C]]+[np.mean(vhs,0)],axis=1))
  actual.append(np.stack(rows))
 return dict(totals=np.stack(summary),observed=np.stack(actual),query=np.stack(tickets))
def dest(src,j,r):return q/f'eval_{src}_{r}'/f'pair{j:03}.npz'
def task(job):
 src,j,reps=job
 group=readsource(src,j);t=time.perf_counter()
 res=[calc(src,j,n,group,reps)for n in ns]
 sec=time.perf_counter()-t
 save(dest(src,j,reps),**{k:np.stack([o[k]for o in res])for k in res[0]},j=j,names=[l[-1]for l in specs],hname=['shared_065'],
  starts=reps,source=src,seconds=sec,z_hash=sha256(group[0].tobytes()).hexdigest())
 return j,sec
