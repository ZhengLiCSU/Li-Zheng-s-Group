"""Multilevel event residual, two resolution checks and fixed-size conditional draws."""
from osc_guard2 import *
from osc_netcache import net,npth
from threshold_rule import allocation_rule
from functools import lru_cache
def upstream(lf,nn,A,s,u,H,g=0):
 # Cheap NN event check is performed after the LF probability screen.
 use640=(np.min(np.abs(nn[:,None]/th-1.),axis=1)<=.1)|np.any((lf[:,None]>=th)!=(nn[:,None]>=th),axis=1)
 if g==1:use640|=(indicator(lf)<=.15)
 if g==2:use640[:]=True
 # 'H' is a shorthand for a deterministic function evaluated on the available fine rows only.
 a=H&use640
 mu,t,b,k=spec(lf,s,u,a,'rich')
 mu=np.where(use640,mu,np.log(nn))
 t=np.where(use640,t,np.maximum(.002,.11*abs(np.log(nn/lf))))
 b=np.where(use640,b,3.25*t)
 k=np.where(use640,k,.10)
 return (mu,t,b,k),use640,a
def input_pool(key,j,g=0):
 z=np.load(loc(key,j));lf=z['lf'];s=z['fine'];w=z['w']
 nn,A=net(key,j,lf)
 u,H=get_aux(key,j,lf,s)
 spec,active,H=upstream(lf,nn,A,s,u,H,g)
 p,v=setup(None,w,lf,j)
 return w,p,v,spec,np.c_[A,active,H]
def hfstage(spec,idx,iw,y,n,h,U,label='rms'):
 s=tuple(t[idx]for t in spec)
 return evaluate(iw,th,nom,s,h,[],U,label,y[idx])
def integrate(j,key,arms=(0,1,6,7),phase_reps=2,methods=('rms',),g=2,parm=None,perms=0):
 w,p,v,spe,cost=input_pool(key,j,g)
 ref=np.load(path(key,j))
 assert np.array_equal(ref['seed'],np.load(loc(key,j))['seed'])
 y=ref['y'];nseed=int(ref['seed'][1])
 # All allocation inputs precede this offline read. Use labels only for evaluation and
 # through the callback protected in threshold_rule.py on the HF stage.
 F=y[:,None]>=th
 pop=w@F/TICK
 res=w[:,None]*(F-p)/TICK
 C=w@p/TICK
 RV=[];VV=[];LI=[];costs=[];ci=[]
 for n in (2048,4096,8192):
  vs=[];ms=[];st=[];locost=[];ss=[]
  for arm in arms:
   plan=make(v,n,arm,parm)
   cond,diag=score_after(plan,res,perms,331551+j)
   vrow=[];srow=[];cr=[];ident=[]
   for r in range(phase_reps):
    U=np.random.default_rng([j,nseed,n,r,8301]).random(3)
    idx,iw=select(plan,U,w)
    assert len(idx)==n
    offs=C-iw@p[idx]/n
    mu=iw@F[idx]/n+offs
    cr.append(cost[idx].sum(0))
    ident.append(np.array([idx.sum(),iw.sum(),iw.max()]))
    vsrt=[];info=[]
    for h in [32,64]:
     a=np.random.default_rng([j,nseed,n,h,r,7324]).random()
     vlocal=[];loss=[]
     for method in methods:
      out=hfstage(spe,idx,iw,y,n,h,a,method)
      assert np.max(abs(out['full']+offs-mu))<1.e-15
      vlocal.append([out['answer']+offs,out['var'],out['full']+offs,out['mis'],out['corrected']])
      loss.append([out['minpi'],out['n_guard'],np.max(out['max_err']/nom),np.sum(out['err5'])])
     vsrt.append(vlocal);info.append(loss)
    vrow.append(vsrt);srow.append(info)
   vs.append(np.stack([cond,diag]));ms.append(vrow);st.append(srow);locost.append(cr);ss.append(ident)
  RV.append(vs);VV.append(ms);LI.append(st);costs.append(locost);ci.append(ss)
 bad=(y[:,None]>=th)!=(spe[0][:,None]>=np.log(th))
 return dict(pop=pop,cond=np.array(RV),tr=np.array(VV),audit=np.array(LI),cost=np.array(costs),order=np.array(ci),j=j,
       count=cost.sum(0),errors=bad.sum(0),outside=bad[~cost[:,2]].sum(0))
def devworker(j):
 t=perf_counter();r=integrate(j,'dev_lf',phase_reps=2,methods=('rms','blend'))
 print(j,round(perf_counter()-t,2),flush=True)
 return r
def start(nw):
 jobs=[j for j in range(48)if npth('dev_lf',j).exists()]
 with ProcessPoolExecutor(nw)as p:x=collect(list(p.map(devworker,jobs)))
 np.savez(W/f'stage640_{len(jobs)}.npz',**x)
 print('groups',len(jobs),'total errors',x['errors'].sum(0),'uncovered',x['outside'].sum(0),'costs',np.round(x['cost'].mean((0,2,3))))
 for j in [0,1]:summarize(x,approx_ref(),j)
