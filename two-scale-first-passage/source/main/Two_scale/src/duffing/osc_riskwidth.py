"""Fit the final HF inclusion score under variation of the response limit.
Loss integrates the conditional Bernoulli squared error along the standardized margin.
No 5120-step sample, dev group or evaluation group enters the fit."""
from osc_tail_compare import *
from scipy.special import stdtr
def label(x,d):
    # amplitude, temporal discretization sensitivity
    return ((x[:,2]>.8).astype(int)+2*(abs(d)>.019).astype(int))
def learned(y,weights,Z):
    order=np.argsort(np.abs(y))
    mass=np.cumsum(weights[order])
    k=np.searchsorted(np.abs(y)[order],Z)
    return .5*(1.-np.r_[0.,mass][k]/mass[-1])
def fit1(Z,D,E,k):
    # score = sum of Student-shaped kernels
    def eval(a):
        s=np.exp(a[0]);r=Z/s
        beta=np.exp(a[1])
        f=-beta*np.log1p(r*r)
        first=np.exp(f)
        score=first.copy()
        d0=first*(2*beta*r*r/(1.+r*r))
        d1=first*f
        if len(a)>2:
            q=r*np.exp(-a[2])
            slope=np.exp(a[4])if len(a)>4 else beta
            g=-slope*np.log1p(q*q)
            sec=np.exp(a[3]+g)
            s2=sec*(2*slope*q*q/(1.+q*q))
            score+=sec
            d0+=s2
            if len(a)==4:d1+=sec*g
        score+=1.e-18
        target=E/score
        Q=target@D
        S=score@D
        grad=D*(1./S-target/score/Q)
        G=[grad@d0,grad@d1]
        if len(a)>2:
            G.extend([grad@s2,grad@sec])
            if len(a)==5:G.append(grad@(sec*g))
        return np.log(Q*S),np.asarray(G)
    b=[(-2.5,4.),(np.log(.4),np.log(12.))]
    if k>=1:b.extend([(np.log(1.5),np.log(1000.)),(-15.,0.)])
    if k==2:b.append((np.log(.4),np.log(12.)))
    c=[]
    for m in [[1.1,.4,1.,-2.,0.],[.35,-.1,2.6,-3.2,-.2],[1.2,.4,4.8,-5.1,.1],[1.65,1.6,2.8,-4.8,-.1]]:
        x=np.array(m[:len(b)])
        r=minimize(eval,x,method='L-BFGS-B',jac=True,bounds=b,options={'maxiter':400,'ftol':1e-13,'gtol':1.e-8})
        if r.success:c.append(r)
    w=min(c,key=lambda a:a.fun)
    return dict(coef=w.x.tolist(),optimum=w.fun)
def train():
    d=sample();z,y,w,idx=training_set()
    b,g,one,dual=tailfit()
    loc,s=standard(d,(b,g));r=(d['err']-loc)/s
    cls=label(d['x'],d['g'])
    # Same features and local scale for each arm.
    sides=np.r_[0.,np.geomspace(.001,5000.,1000)]
    x=.5*(sides[1:]+sides[:-1]);dx=np.diff(sides)
    p=cdf_h(-x,one)
    values=[]
    for k in [-1,0,1,2,3]:
        I=np.ones(len(r),bool)if k==-1 else cls==k
        w0=w[I]*s[I]
        risk=learned(r[I],w0,x)
        f=(p**2+(1.-2.*p)*risk)
        # shrink unsupported outer probabilities towards the global empirical tail
        if k==-1:all_=f.copy()
        else:f=(f*I.sum()+all_*800.)/(I.sum()+800)
        energy=(1.-1.e-4)*f+1.e-4*.25/(1.+(x/4.)**2)**1.5
        a=[fit1(x,dx,energy,j)for j in [0,1,2]]
        print(k,I.sum(),np.round([np.exp(j['optimum']*.5)for j in a],4),'widths',np.round(np.exp(a[1]['coef']),4))
        values.append(a)
    (FOLDER/'widths.json').write_text(json.dumps(values,indent=2))
@lru_cache(None)
def load_fit():
    return json.loads((FOLDER/'widths.json').read_text())
def evaluate(X,p):
    s,b=np.exp(p[:2])
    v=(X/s)**2
    r=(1+v)**(-b)
    if len(p)>2:
        h,amp=np.exp(p[2:4])
        b2=np.exp(p[4])if len(p)>4 else b
        r+=amp*(1+v/(h*h))**(-b2)
    return r/(1+np.exp(p[3])if len(p)>2 else 1.)
