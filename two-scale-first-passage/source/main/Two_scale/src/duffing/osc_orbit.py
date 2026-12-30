"""Auxiliary probability control using the same realization of the Duffing force.
Conditional integration over changing amplitude while keeping all 16 harmonics unchanged."""
from osc_screen import *
import sys
from numba import njit
from math import exp
from time import perf_counter
@njit(cache=True)
def integrate(x,Pm,jlog,R,steps,st):
    # Each step is an exact finite orbit. Do not truncate a state-dependent interval.
    step=12./steps
    out=np.empty(len(x))
    table=np.empty((steps,6))
    num=np.empty(steps);deno=np.empty(steps)
    test=0.
    for i in range(len(x)):
        t=x[i,2]
        if t < -4 or t >=8:
            out[i]=st[i]
            continue
        index=int(np.floor((t+4.)/step))
        top=-1.e300
        s=0.
        for k in range(3,19):s+=x[i,k]**2
        for h in range(steps):
            dt=(h-index)*step
            r=exp(-.45*dt)
            table[h,0]=1.
            table[h,1]=dt
            table[h,2]=dt*dt
            table[h,3]=r
            table[h,4]=r*r
            table[h,5]=dt*r
            val=-.5*(x[i,0]**2+x[i,1]**2+(t+dt)**2+s*r*r)-7.2*dt
            num[h]=val
            top=max(top,val)
        tot=0.
        for h in range(steps):
            a=exp(num[h]-top)
            deno[h]=.1*a
            tot+=a
        for j in range(len(Pm)):
            a0=0.;a1=-7.2;a2=0.;a3=0.;a4=0.;a5=0.
            for k in range(19):
                q=Pm[j,k]+x[i,0]*R[j,k,0]+x[i,1]*R[j,k,1]+t*R[j,k,2]
                p=R[j,k,2]
                l=0.
                for m in range(3,k+1):l+=x[i,m]*R[j,k,m]
                a0-=.5*q*q;a1-=q*p;a2-=.5*p*p;a3-=q*l;a4-=.5*l*l;a5-=l*p
            a0+=jlog[j]-top
            for h in range(steps):
                v=a0+a1*table[h,1]+a2*table[h,2]+a3*table[h,3]+a4*table[h,4]+a5*table[h,5]
                deno[h]+=exp(v)
        test=max(test,abs(deno[index]*st[i]-exp(num[index]-top)))
        out[i]=tot/deno.sum()
    return out,test
def orbit(z,w,nsteps=24):
    mu,_,_,R,logpi=physics().gaussian_parameters()
    a=-np.einsum('ijk,ik->ij',R,mu)
    b,t=integrate(z,a,logpi,np.ascontiguousarray(R),nsteps,w)
    assert t<1.e-9 and np.all((b>0.)&(b<=10.+1.e-10)),t
    return b
def trial(key,j):
    f=np.load(loc(key,j))
    z,w,lf,y=[f[k]for k in ['z','w','lf','fine']]
    levels=physics().levels
    p=features(lf)[1]
    a=orbit(z,w)
    g=y[:,None]>=levels
    means=[]
    for d in [w[:,None]*g,a[:,None]*g,w[:,None]*(g-p)+a[:,None]*p]:
        means.append([d.mean(0),d.var(0,ddof=1)])
    return np.array(means)
