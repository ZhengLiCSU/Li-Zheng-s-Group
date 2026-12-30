"""A stronger single kernel can learn a separate shape at zero and in the far tails."""
from osc_riskwidth import *
def general(s,t):
    g=np.exp(t[1]);m=np.exp(t[2])
    a=m*(np.log(np.maximum(abs(s),1e-30))-t[0])
    f=np.exp(-g/m*np.logaddexp(0.,a))
    if len(t)>3:
        p=expit(t[4])
        r=np.exp(-g/m*np.logaddexp(0.,a-m*t[3]))
        f+=p*(r-f)
    return f
def fit(Z,D,E,pool,dual):
    def loss(a):
        s=general(Z,a)+1.e-18
        return np.log((s@D)*((E/s)@D))
    box=[(-2.5,4.),(np.log(.70),np.log(24.)),(np.log(.25),np.log(14.))]
    if dual:box.extend([(np.log(1.5),np.log(1000.)),(-15.,0.)])
    v=pool[int(dual)]['coef']
    base=[v[0],v[1]+np.log(2.),np.log(2.)]+v[2:]
    starts=[base,[1.,.1,-.65,2.4,-2.],[.8,.35,.85,4.,-6.],[1.,.68,.9,5.4,-4.]]
    R=[minimize(loss,z[:len(box)],method='L-BFGS-B',bounds=box,options={'ftol':1.e-13,'maxiter':300}) for z in starts]
    r=min(R,key=lambda a:a.fun)
    assert r.fun<=pool[int(dual)]['optimum']+.00001,(dual,r.fun,pool[int(dual)])
    return dict(coef=r.x.tolist(),optimum=float(r.fun))
def calib():
    d=sample();z,y,w,idx=training_set();b,g,one,dual=tailfit()
    loc,s=standard(d,(b,g));r=(d['err']-loc)/s
    cls=label(d['x'],d['g'])
    sides=np.r_[0.,np.geomspace(.001,5000.,1000)]
    x=.5*(sides[1:]+sides[:-1]);dx=np.diff(sides)
    p=cdf_h(-x,one)
    values=[];bank=load_fit()
    for k in [-1,0,1,2,3]:
        I=np.ones(len(r),bool)if k==-1 else cls==k
        w0=w[I]*s[I]
        risk=learned(r[I],w0,x)
        f=p**2+(1.-2.*p)*risk
        if k==-1:all_=f.copy()
        else:f=(f*I.sum()+all_*800.)/(I.sum()+800.)
        energy=(1.-1.e-4)*f+1.e-4*.25/(1.+(x/4.)**2)**1.5
        a=[fit(x,dx,energy,bank[k+1],d0)for d0 in [False,True]]
        print(k,np.round([np.exp(j['optimum']*.5)for j in a],6),'ratio',np.round(np.exp(a[1]['coef'][3]),3))
        values.append(a)
    (FOLDER/'fuller.json').write_text(json.dumps(values,indent=2))
@lru_cache(None)
def trained():
    return json.loads((FOLDER/'fuller.json').read_text())
ranking=['one','two','flex_one','flex_two','two_shapes','posterior']
def final_scores(x,lf,m,t,wt,c):
    cls=label(x,np.log(m/lf))+1
    # For a given x the two kernels here have the same centre.
    fx=trained()
    s=load_fit()
    Q=np.empty((5,len(t),3))
    for k in [1,2,3,4]:
        I=cls==k
        a=t[I]
        Q[0,I]=evaluate(a,s[k][0]['coef'])
        Q[1,I]=evaluate(a,s[k][1]['coef'])
        Q[2,I]=general(a,fx[k][0]['coef'])
        Q[3,I]=general(a,fx[k][1]['coef'])
        Q[4,I]=evaluate(a,s[k][2]['coef'])
    return [np.linalg.norm(v*wt,axis=1)for v in Q]+[pscore(c,c,wt)]
