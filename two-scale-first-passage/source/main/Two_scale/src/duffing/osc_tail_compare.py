"""Vary the final HF selection rule alone. All arms share the candidates and the pilot."""
from osc_tail_design import *
from design import allocation,phaseplan,draw
from assessment import moments
import numpy as np
def resolution_limited(x,lf,a,b,mode):
    d=np.log(a/lf)
    flagged=(np.abs(d)>.035)
    if mode=='none':flagged[:]=False
    if mode in ('outer','physical','sensitive','variable'):
        near=np.min(np.abs(np.log(a[:,None]/th)),axis=1)
        original=near<=.02+.25*abs(d)
        if mode=='outer':
            flagged|=original&(abs(d)>.015)
        if mode=='sensitive':
            flagged|=original&((x[:,2]>1.)|(abs(d)>.015))
        if mode=='physical':
            flagged|=original&((x[:,2]>1.)|(abs(d)>.02)|(x[:,6]<-1.5))
        if mode=='variable':
            flagged|=original&((x[:,2]>1.2)|((d>.008)&(near>.0006)))
    if mode=='edge':flagged|=np.min(np.abs(np.log(a[:,None]/th)),axis=1)>.012
    if mode=='rare':flagged|=(abs(d)>.025)
    # b is the 1280-step response on the emergency subset only
    beta,g,s,t=tailfit()
    z,shift,sigma=features_h(x,d,a,None)
    a0=np.log(a)+shift+sigma*(z@beta)
    sc=sigma*np.exp(np.clip(z@g,-3.,1.))
    k=np.flatnonzero(flagged)
    steps=np.log(b[k]/a[k])
    a0[k]=np.log(b[k])+steps/15.
    sc[k]=np.maximum(2.e-6,.06*abs(steps))/1.5
    return a0,sc,flagged
def pscore(c,p,w):
    return np.linalg.norm(w*np.sqrt(np.maximum(0.,p*(1.-p)+(p-c)**2)),axis=1)
def cdf_h(y,f):
    u=y/f['scale']
    p=stdtr(f['dof'],u)
    if f['mixture']>0.:
        a=stdtr(f['dof'],u/f['outer_ratio'])
        p+=f['mixture']*(a-p)
    return p
def prep(x,lf,a,b,wt,mode,read):
    m,s,flag=resolution_limited(x,lf,a,b,mode)
    w=wt[:,None]/nom
    beta,g,u,v=tailfit()
    base=(m[:,None]-np.log(th))/s[:,None]
    P=cdf_h(base,u)
    J=np.argsort(-pscore(P,P,w),kind='stable')[:6]
    obs=np.array([read(int(i)) for i in J])
    z=np.clip((np.log(obs)-m[J])/s[J],-5.,5.)
    d=z.sum()/(40.+len(J))
    f=np.sqrt((40.+np.sum(((z-d)/1.8)**2))/(40.+len(J)))
    t=(base+d)/f
    c=cdf_h(t,u)
    mix=cdf_h(t,v)
    return J,obs,c,mix,t,flag
def scores(t,w,c,mix):
    beta,g,u,v=tailfit()
    one=pscore(c,c,w)
    dual=pscore(c,mix,w)
    narrow=pscore(c,stdtr(v['dof'],t/v['scale']),w)
    broad=pscore(c,stdtr(v['dof'],t/(v['scale']*v['outer_ratio'])),w)
    rms=pscore(c,stdtr(v['dof'],t/(v['scale']*np.sqrt(1+v['mixture']*(v['outer_ratio']**2-1)))),w)
    return [one,dual,narrow,broad,rms]
def selected(H,mask,score,eps=.03):
    p=np.ones(len(mask))
    p[mask]=allocation(score[mask],H-(~mask).sum(),eps)
    plan=phaseplan(p,np.arange(len(p)))
    return p,plan
def trial(j,key,mode,starts,scoring=scores):
    data=inputs(key,j)
    x,w,k,p,lf,med,st=data
    v,flag=get_aux(key,j,lf,med)
    hf=np.load(path(key,j))['y']
    r=materialize()
    values=[];use=[]
    for i,n,b,stage,draws,us in sample_population(data,[r[1]],SEEDS,starts):
        group=[];cases=[]
        for j1,(ids,wt)in enumerate(draws):
            trial_values=[]
            J,obs,c,mix,t,marked=prep(x[ids],lf[ids],med[ids],v[ids],wt,mode,lambda k:hf[ids[k]])
            assert np.all(~marked|flag[ids])
            mask=np.ones(n,bool);mask[J]=False
            ww=wt[:,None]/nom
            proposals=scoring(t,ww,c,mix)
            # Scoring starts only after candidates, pilot and the placement rule have been determined.
            truth=hf[ids,None]>=th
            E=ww*(truth-c)/n
            for H in (32,64):
                trial_values.append([moments(phase,E,p0)for p0,phase in (selected(H,mask,score) for score in proposals)])
            group.append(trial_values)
            cases.append(marked.sum())
        values.append(group);use.append(cases)
    return np.array(values),np.array(use)
def testing(m,mode,starts):
    A=[];B=[];t=perf_counter()
    for j in range(m):
        a,b=trial(j,'dev_lf',mode,starts)
        A.append(a);B.append(b)
        if j%10==0:print(j,round(perf_counter()-t),flush=True)
    out=np.stack(A)
    print('intermediate',np.mean(B,(0,2)))
    print('SD % nominal',100*np.sqrt(out.mean((0,1,2,3,5))))
    print('per row',np.round(100*np.sqrt(out.mean((0,2,5))).reshape(6,-1),5))
    print('wins',np.sum(out.mean((0,2))[:,:,1]<out.mean((0,2))[:,:,0]))
    atomic(FOLDER/f'dev_probe_{m}_{mode}_{starts}.npz',vals=out,checks=np.stack(B))
