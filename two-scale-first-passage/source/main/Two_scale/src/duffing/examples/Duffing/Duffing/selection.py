"""Three-threshold sequential correction for the Duffing benchmark."""
from experiment import LIMITS
import math
import numpy as np
from numba import njit
from scipy.special import ndtr
from scipy.spatial import cKDTree

METHODS = ("local_trust", "local_trust_risk")

@njit(cache=True)
def update(x,m,g,sel,S,G,j,rad,delta,sd):
    out=np.empty((len(sel),5))
    for col,k in enumerate(sel):
        if j>=0:
            dd=0.
            for h in range(x.shape[1]):
                d=x[k,h]-x[j,h]
                dd+=d*d
            r=math.sqrt(dd)/rad
            if r<1.:
                a=1-r
                v=m[k]-m[j]
                f=math.exp(-.5*(v/.10)**2)
                K=a**4*(1+4*r)*f
                S[k,0]+=K
                S[k,1]+=K*delta
                S[k,2]+=K*delta*delta
                f0=K*(-v/.01)
                S[k,3]+=f0
                S[k,4]+=f0*delta
                scale=-20*(a**3)*f/(rad*rad)
                for h in range(x.shape[1]):
                    val=scale*(x[k,h]-x[j,h])
                    G[k,h,0]+=val
                    G[k,h,1]+=val*delta
        div=1+S[k,0]
        shift=S[k,1]/div
        variation=(S[k,2]-2.*shift*S[k,1]+shift**2*S[k,0])/div
        coef=S[k,4]-shift*S[k,3]
        norm2=0.
        for h in range(x.shape[1]):
            u=g[k,h]
            q=u+(G[k,h,1]-G[k,h,0]*shift+coef*u)/div
            norm2+=q*q
        out[col,0]=shift
        out[col,1]=math.sqrt(sd*sd+max(variation,0.))
        out[col,2]=S[k,0]
        out[col,3]=max(math.sqrt(norm2),.05)
        out[col,4]=m[k]+shift
    return out

class Predict:
    def __init__(self,n,d,width):
        self.S=np.zeros((n,5));self.G=np.zeros((n,d,2));self.width=width;self.count=0
    def __call__(self,w,s,m,x,gradient,past,observed,remaining,radii):
        assert len(past)==self.count
        if self.count==0:
            self.sc=np.maximum((w*s).mean(0),1e-12)
            self.ws=(w/self.sc)**2
            self.m=m[:,0].copy()
            self.offset=m[0]-self.m[0]
            j=-1;r=1.;diff=0.
        else:
            j=past[-1];r=radii[-1];diff=observed[-1,0]-self.m[j]
        self.count+=1
        u=update(x,self.m,gradient,remaining,self.S,self.G,j,r,diff,self.width)
        loc=u[:,4:5]+self.offset
        pred=1.*(loc>=0)
        er=ndtr(-np.abs(loc)/u[:,1:2])
        return dict(pi=pred,corrected=loc,b=w[remaining]*(pred-s[remaining]),
                distance=np.min(abs(loc),axis=1)/u[:,3],risk=np.sum(self.ws[remaining]*er,axis=1),error_risk=er,
                shift=u[:,0],sigma=u[:,1],support_mass=u[:,2])

def gradient(z,margin):
    # Same local ridge solution as initial_geometry.local_geometry; bounded workspace.
    scale=np.maximum(z.std(0),.1);x=(z-z.mean(0))/scale
    n,d=x.shape
    grad=np.empty_like(x)
    k=min(46,n-1)
    neighbors=np.empty((n,k),dtype=np.int64)
    norm=(x*x).sum(1)
    for i in range(0,n,192):
        s=slice(i,i+192)
        D=norm[s,None]+norm[None,:]-2*x[s]@x.T
        ids=np.argpartition(D,k,axis=1)[:,:k+1]
        order=np.argsort(np.take_along_axis(D,ids,axis=1),axis=1)
        ids=np.take_along_axis(ids,order,axis=1)[:,1:]
        neighbors[s]=ids
        diff=x[ids]-x[s,None,:]
        dist2=(diff**2).sum(2)
        W=np.exp(-dist2/np.maximum(dist2[:,-1:],1.e-12))
        R=diff.transpose(0,2,1)*W[:,None,:]
        A=R@diff
        pen=.05*np.maximum(np.trace(A,axis1=1,axis2=2)/d,1e-12)
        A+=pen[:,None,None]*np.eye(d)
        rhs=R@((margin[ids,0]-margin[s,0,None])[:,:,None])
        grad[s]=np.linalg.solve(A,rhs)[:,:,0]
    return dict(x=x,gradient=grad,neighbors=neighbors)

class LocalGeometry:
    """Exact nearest neighbors with a static original cloud and appended points.

    An original point outside a center's initial k nearest neighbors cannot
    enter the k nearest after new points are added. Compare only the initial
    k and all previously generated perturbations. Keep original indexing for
    the trust radii and identities of the 64 gradients updated each step.
    """
    def __init__(self, z, m, g, r):
        self.x = g["x"]
        self.m = m
        self.gradient = g["gradient"].copy()
        self.scale = np.maximum(z.std(0), .1)
        self.mean = z.mean(0)
        np.testing.assert_allclose(self.x, (z-self.mean)/self.scale, rtol=1e-12, atol=1e-12)
        n,d = self.x.shape
        self.tree = cKDTree(self.x)
        self.k = min(46, n-1)
        self.neighbors = g.get("neighbors")
        self.radii = np.empty(r)
        self.coords = np.empty((n+10*r,d))
        self.values = np.empty(n+10*r)
        self.coords[:n] = self.x
        self.values[:n] = m[:,0]
        self.nsteps = 0

    def radii_for(self, past):
        assert len(past) == self.nsteps
        return self.radii[:self.nsteps]

    def add(self, j, rng, cheap_margin):
        n,d = self.x.shape
        k = self.k
        dist, order = self.tree.query(self.x[j], k=min(129,n))
        self.radii[self.nsteps] = 2*max(float(dist[-1]), .05)
        radius = max(float(dist[k]), .05)
        delta = rng.normal(size=(5,d))*(.35*radius/np.sqrt(d))
        xx = self.x[j]+np.concatenate((delta,-delta),axis=0)
        zz = xx*self.scale+self.mean
        mm = np.asarray(cheap_margin(zz),float)
        assert mm.shape==(10,3) and np.isfinite(mm).all()
        self.nsteps += 1
        end = n+10*self.nsteps
        self.coords[end-10:end] = xx
        self.values[end-10:end] = mm[:,0]
        affected = order[:min(n,64)]
        centers = self.x[affected]
        if self.neighbors is None:
            near = self.tree.query(centers,k=k+1)[1][:,1:]
        else:
            near = self.neighbors[affected]
        extra = self.coords[n:end]
        original_dist = np.sum((self.x[near]-centers[:,None,:])**2,axis=2)
        added_dist = (np.sum(centers*centers,1)[:,None] +
                      np.sum(extra*extra,1)[None,:] - 2*centers@extra.T)
        ds = np.concatenate((original_dist,added_dist), axis=1)
        pos = np.argpartition(ds,k-1,axis=1)[:,:k]
        perm = np.argsort(np.take_along_axis(ds,pos,axis=1),axis=1)
        pos = np.take_along_axis(pos,perm,axis=1)
        ix = np.where(pos<k,np.take_along_axis(near,np.minimum(pos,k-1),axis=1),pos+n-k)
        diff = self.coords[ix]-centers[:,None,:]
        dist2 = np.sum(diff*diff,axis=2)
        weight = np.exp(-dist2/np.maximum(dist2[:,-1:],1.e-12))
        R = diff.transpose(0,2,1)*weight[:,None,:]
        A = R@diff
        penalty = .05*np.maximum(np.trace(A,axis1=1,axis2=2)/d,1e-12)
        A += penalty[:,None,None]*np.eye(d)
        rhs = R@((self.values[ix]-self.m[affected,0,None])[:,:,None])
        self.gradient[affected] = np.linalg.solve(A,rhs)[:,:,0]
        return zz,mm

def selection_law(distance,risk,mode,band=None):
    assert np.isfinite(distance).all() and np.isfinite(risk).all() and np.all(risk>=0)
    N=len(distance)
    if band is None:
        band=np.zeros(N,bool)
        band[np.argsort(distance,kind='stable')[:max(1,int(np.ceil(N/8)))]]=True
    assert mode in METHODS
    eligible=band if mode=='local_trust' else np.ones(N,bool)
    local=np.zeros(N);score=np.sqrt(risk[eligible])
    score=np.ones_like(score) if score.max()==0 else score/score.max()
    local[eligible]=score/score.sum()
    p=.2/N+.8*local
    assert np.isfinite(p).all() and np.all(p>=0) and abs(p.sum()-1)<1e-12
    return p,band

def split(z,h,method,limits):
    T=np.asarray(limits,dtype=float)
    assert T.shape==(2,) and T[0]<T[1]
    if method=='standard':return np.empty(0,dtype=int),np.arange(len(z)),0
    assert method in ('support','blend')
    gap=np.maximum(T[0]-z[:,2],z[:,2]-T[1])
    out=np.flatnonzero(gap>0.)
    r=len(out)
    if r>=h:out=out[np.argsort(-gap[out],kind='stable')[:h-1]]
    take=np.ones(len(z),dtype=bool);take[out]=False
    return out,np.flatnonzero(take),r

def plan_probs(v,remain,predictor,method):
    p,band=selection_law(v['distance'],v['risk'],'local_trust')
    small=p
    if method=='blend':
        sig=np.sqrt(np.maximum(v['sigma']**2-.05**2,0.)+.002**2)
        mis=ndtr(-abs(v['corrected'])/sig[:,None])
        small,bd=selection_law(v['distance'],np.sum(predictor.ws[remain]*mis,axis=1),'local_trust',band)
        assert np.array_equal(bd,band)
        mix=.5*p+.5*small
    else:mix=p
    assert np.min(mix)>=.2/len(remain)-1e-15 and abs(mix.sum()-1.)<2.e-12
    return mix,band,p,small

def prepare(z,proxy,keep,scores):
    m=np.log(proxy[keep,None]/LIMITS)
    x=z[keep]
    g=gradient(x,m)
    return x,m,scores[keep],g

def loop(z,w,proxy,scores,h,method,sol,uniforms,local_rng,limits,precomputed=None,inspection=None):
    z,w,proxy,uniforms=[np.asarray(v,float) for v in (z,w,proxy,uniforms)]
    n=len(z)
    assert z.shape==(n,19) and w.shape==(n,3) and proxy.shape==(n,)
    assert 1 <= h < n and np.all((uniforms>=0)&(uniforms<1))
    assert np.isfinite(w).all() and (w>=0).all() and np.isfinite(z).all()
    assert np.isfinite(proxy).all() and (proxy>0).all()
    out,keep,eligible=split(z,h,method,limits)
    b=len(out);r=h-b;M=len(keep)
    assert r>=1 and M>r and len(uniforms)==h
    net_event=scores
    raw=(net_event*w).mean(0)
    # Solve the deterministic stratum. These terms are never divided by a random probability.
    exact=np.array([sol(j) for j in out],float).reshape(-1)
    assert np.isfinite(exact).all() and (exact>0).all()
    deterministic=((1.*(exact[:,None]>=LIMITS)-net_event[out])*w[out]).sum(0)/n
    x,m,s,g=prepare(z,proxy,keep,scores) if precomputed is None else precomputed
    assert len(m)==M and np.array_equal(x,z[keep]) and np.array_equal(s,net_event[keep])
    wr=w[keep];geom=LocalGeometry(x,m,g,r)
    predict=Predict(M,x.shape[1],.05);seen=np.zeros(M,bool);ids=np.zeros(r,int)
    observed=np.zeros((r,3));obs=np.empty(r);sel=np.empty(r);p1=np.empty(r);p2=np.empty(r)
    known=np.zeros(3);base=np.empty((r,3));innovation=np.empty((r,3));in_band=np.empty(r,bool);mloc=np.empty(r)
    coords=np.empty((r,10,19));additional=np.empty((r,10))
    for d in range(r):
        rr=np.flatnonzero(~seen);past=ids[:d]
        v=predict(wr,s,m,g['x'],geom.gradient,past,observed[:d],rr,geom.radii_for(past))
        p,band,wide,narrow=plan_probs(v,rr,predict,method)
        cdf=p.cumsum();cdf[-1]=1.
        k=int(np.searchsorted(cdf,uniforms[d],side='right'));j=int(rr[k])
        assert not seen[j]
        base[d]=(known+v['b'].sum(0))/n
        ids[d]=j;in_band[d]=band[k];p1[d]=wide[k];p2[d]=narrow[k];sel[d]=p[k];mloc[d]=v['corrected'][k,0]
        if inspection is not None:
            inspection(d,keep[rr],p,band,v['pi'][:,0],raw+deterministic+base[d],keep[j],wide,narrow)
        # The policy has no further access to the unobserved candidate responses.
        obs[d]=sol(keep[j])
        assert np.isfinite(obs[d]).all() and obs[d].max()>0
        observed[d]=np.log(obs[d]/LIMITS)
        y=1.*(obs[d]>=LIMITS)
        innovation[d]=(wr[j]*(y-v['pi'][k]))/(n*sel[d])
        known+=wr[j]*(y-s[j]);seen[j]=True
        zz,mm=geom.add(j,local_rng,sol.local);coords[d]=zz;additional[d]=mm[:,0]
    assert len(set(out).union(keep[ids]))==h
    estimate=raw+deterministic+(base+innovation).mean(0)
    steps=raw+deterministic+(base+innovation).cumsum(0)/np.arange(1,r+1)[:,None]
    return dict(raw=raw,estimate=estimate,steps=steps,eligible=eligible,exact_ids=out,exact_peaks=exact,exact_term=deterministic,
        ids=keep[ids],hf_peaks=obs,p_select=sel,original_p=p1,other_p=p2,in_band=in_band,local_margin=mloc,base=base,
        innovation=innovation,local_z=coords,local_log=additional,uniforms=uniforms,selection_count=r)
