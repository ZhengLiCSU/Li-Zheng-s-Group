"""Additional sensitivity study outside Table 7. The held-out populations are never used to select K."""
from pathlib import Path
from rebuild import D, N, DATA, ROOT, Samples, allocate, conditional, moments, groups, nom, write, SPEEDS
import numpy as np
import argparse
CHOICES=(1,2,4,8,16,32)
def fit_candidates(pop, dest):
    dev={k:[] for k in CHOICES}
    for i,score,q in pop.matrices(20):
        order=np.argsort(score,kind='stable')
        for k in CHOICES:
            v=q[None] if k==1 else q[order].reshape(k,N//k,6)
            dev[k].append(moments(v))
    fits={}; score=[]; counts=[]; train=[]
    for k in CHOICES:
        m=np.mean(dev[k],axis=0)
        vy,c,vx=m
        beta=np.divide(c,vx,out=np.zeros_like(c),where=vx>0)
        R=((vy-beta*c)/nom**2).sum(1)
        L=(beta**2*vx/nom**2).sum(1)
        plans=[]
        for n,h in D:
            H=allocate(R,h,np.ones(k))
            M=allocate(L,n,H)
            assert np.all(H<=M) and H.sum()==h and M.sum()==n
            for j in range(k):
                counts.append([k,n,h,j+1,*beta[j],H[j],M[j]])
            plans.append(np.stack([H,M]))
        plans=np.stack(plans)
        fits[k]=(beta,plans)
        # The full-group mean is independent of K. The expected conditional
        # variances on development groups give the design objective.
        risk=(conditional(m,beta,plans)/nom**2).mean(-1)
        score.append(risk)
        for (n,h),x in zip(D,risk):train.append([k,n,h,x])
    choice=np.array(CHOICES)[np.argmin(np.array(score),axis=0)]
    write(dest/'development_loss.csv',['K','n','h','estimated_relative_selection_variance'],train)
    write(dest/'allocations.csv',['K','n','h','stratum','beta50','beta45','beta40','HF','proxy'],counts)
    write(dest/'selected.csv',['n','h','K'],[[n,h,k]for (n,h),k in zip(D,choice)])
    print('choices by setting',choice,flush=True)
    return choice,fits

def sensitivity_intervals(g,refgroups,means,variances):
    # The development choice is kept fixed across bootstrap replicates.
    # The family consists of two samples, all/32/64 HF summaries, and two contrasts.
    p=refgroups.mean(0)
    diff=means-p
    sec=diff*diff+variances
    first=diff.reshape(g,3,3,2,3).mean(2)
    second=sec.reshape(g,3,3,2,3).mean(2)
    M=np.stack((first,second),axis=-1).reshape(g,-1)
    rng=np.random.default_rng(5194532+g)
    def gain(raw):
        a=np.concatenate((raw.mean(-1,keepdims=True),raw),axis=-1)
        return 100*(1-np.sqrt(a[:,1:]/a[:,:2]))
    point=gain((second.mean(0,keepdims=True)/p**2).mean(-1))[0]
    reps=[]
    for _ in range(250):
        idx=rng.multinomial(g,np.ones(g)/g,size=200)/g
        rr=rng.multinomial(len(refgroups),np.ones(len(refgroups))/len(refgroups),size=200)/len(refgroups)
        a=(idx@M).reshape(200,3,2,3,2)
        R=(rr@refgroups)[:,None,None,:]
        d=R-p
        z=((a[...,1]-2*d*a[...,0]+d*d)/R**2).mean(-1)
        assert z.min()>0
        reps.append(gain(z))
    lo,hi=np.quantile(np.concatenate(reps),[.025/12,1-.025/12],axis=0)
    return [[g,kind,h,point[i,j],lo[i,j],hi[i,j]]for i,kind in enumerate(('FromDev relative to K8','TwoScale relative to FromDev'))for j,h in enumerate(('all',32,64))]
def score_sample(g,pop,choice,fit,rows,totals,ci):
    with np.load(DATA/f'compare_{g}.npz')as obj:
        refgroups=obj['reference']
        ref=refgroups.mean(0)
        two_m=obj['conditional_mu'][:,:,3]
        two_v=obj['conditional_var'][:,:,3]
        two=(obj['conditional_mu'][:,:,3]-ref)**2+obj['conditional_var'][:,:,3]
        p=obj['direct_mu'][:,2]
    with np.load(DATA/f'nested_{g}.npz')as f:
        ids=f['hash_id']; target={k:f['conditional'+str(k)]for k in (1,8)}
    v={k:[]for k in CHOICES}
    for i,score,q in pop.matrices(g,ids):
        np.testing.assert_allclose(q[:,:3].mean(0),p[i],rtol=1e-12)
        ordered=q[np.argsort(score,kind='stable')]
        for k in CHOICES:
            x=q[None]if k==1 else ordered.reshape(k,N//k,6)
            v[k].append(conditional(moments(x),*fit[k]))
    for k in (1,8):np.testing.assert_allclose(v[k],target[k],rtol=1e-10,atol=1e-23)
    errs={k:((p[:,None]-ref)**2+u)/ref**2 for k,u in v.items()}
    errs['FromDev']=np.stack([errs[k][:,i]for i,k in enumerate(choice)],axis=1)
    errs['TwoScale']=two/ref**2
    for k,a in errs.items():
        loss=a.mean(0); r=100*np.sqrt(loss)
        for i,(n,h)in enumerate(D):
            for j,s in enumerate(SPEEDS):rows.append([g,k,n,h,s,r[i,j]])
        rh=100*np.sqrt(loss.reshape(3,2,3).mean((0,2)))
        total=100*np.sqrt(loss.mean())
        ratio=100*(1-np.sqrt((two/ref**2).mean()/a.mean()))
        totals.append([g,k,*rh,total,ratio])
        print(g,k,'RRMSE',np.round(rh,7),total,'reduction',ratio,flush=True)
    means=np.stack([np.broadcast_to(p[:,None,:],two_m.shape)]*2+[two_m],axis=1)
    var=np.stack([np.array(v[8]),np.stack([np.array(v[k])[:,i] for i,k in enumerate(choice)],axis=1),two_v],axis=1)
    ci.extend(sensitivity_intervals(g,refgroups,means,var))
    a=errs['FromDev'].mean(0);b=errs['TwoScale'].mean(0)
    print(g,'positive changes',int((a>b).sum()),'of 18; minimum %',100*(1-np.sqrt(b/a)).min(),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'strata_results')
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    pop=Samples(args.inputs);choice,fit=fit_candidates(pop,args.output)
    rows=[];totals=[];ci=[]
    for g in (512,768):score_sample(g,pop,choice,fit,rows,totals,ci)
    write(args.output/'strata_intervals.csv',['groups','contrast','hf','gain_pct','sim95_lo','sim95_hi'],ci)
    write(args.output/'strata_detail.csv',['groups','K','n','h','speed_m_s','rrmse_pct'],rows)
    write(args.output/'strata_summary.csv',['groups','K','rrmse32_pct','rrmse64_pct','rrmse_pct','two_scale_gain_pct'],totals)
if __name__=='__main__':main()

