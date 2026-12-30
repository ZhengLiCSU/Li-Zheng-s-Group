"""Develop a local stochastic discretization model from LF peak data only.
HF observations do not enter fitting. The predicted family concerns the final selection."""
from osc_lock2 import *
from scipy.special import expit,ndtr,stdtr,gammaln
from scipy.optimize import minimize
from pathlib import Path
from functools import lru_cache
from time import perf_counter
import json
FOLDER=W/'posterior'
def training(j):
    key='train_lf'
    x,w,k,p,lf,m,st=inputs(key,j)
    b,go=get_aux(key,j,lf,m)
    d=np.log(m/lf)
    # restrict to a neighbourhood observed with the aligned, higher grid
    h=np.argmin(abs(np.log(m[:,None]/th)),axis=1)
    ux=(np.abs(np.log(m/th[h]))<.014)&(abs(d)<.035)
    assert np.all(go[ux])
    err=np.log(b[ux]/m[ux])*16./15.
    return dict(x=x[ux],w=w[ux],h=h[ux],g=d[ux],med=m[ux],err=err,selected=go.sum())
def features_h(x,g,med,h):
    shift=.5*g/((640/256)**4-1.)-.00006
    sigma=.000052+.004*abs(g)
    # the physical distance of the 640-grid peak to the closest nominal level is excluded
    g1=(g/.018).clip(-2.,2.)
    g2=abs(g1)-.5
    d0=g1**2
    A=x[:,4]-.7
    B=x[:,3]*.50
    u=np.log(med/4.)
    g3=np.minimum(abs(g1),.10)/.10-.5
    amp=x[:,2]*.5
    Z=np.column_stack((np.ones(len(g)),g1,g2,d0,A,B,amp,x[:,5]/3,x[:,6]/3,u*4,g3,
                     u*g1*4,g2*B,A*B,amp*g1,amp*u*4))
    return Z,shift,sigma
def sample():
    path=FOLDER/'dev_T.npz'
    if not path.exists():
        q=[training(j)for j in range(20)]
        atomic(path,**{s:np.concatenate([d[s]for d in q])for s in ('x','w','h','g','med','err')},
               idx=np.concatenate([np.full(len(d['x']),j)for j,d in enumerate(q)]))
    return np.load(path)
def training_set():
    d=sample()
    W=d['w']/nom[d['h']]
    Z,c,s=features_h(d['x'],d['g'],d['med'],d['h'])
    y=(d['err']-c)/s
    return Z,y,np.clip(np.sqrt(W),.1,10.),d['idx']

def dist(m,kind):
    if kind==0:return ndtr(m)
    if kind==1:return stdtr(2.,m)
    if kind==2:return stdtr(4.,m)
    return expit(1.7*m)
def standard(d,m):
    b,g=m
    z,c,s=features_h(d['x'],d['g'],d['med'],d['h'])
    loc=c+s*(z[:,:len(b)]@b)
    sc=s*np.exp(np.clip(z@g,-3.,1.))
    return loc,sc

from scipy.special import logsumexp

@lru_cache(None)
def tailfit():
    m=json.loads((FOLDER/'tails.json').read_text())
    return np.array(m['b']),np.array(m['g']),m['single'],m['two']
