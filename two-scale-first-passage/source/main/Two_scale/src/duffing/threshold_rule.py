"""Budgeted correction for scalar peak responses at multiple thresholds."""
from design import allocation,phaseplan,draw
from assessment import moments
import numpy as np
from scipy.special import ndtr
def choose(limits,mult,mu,s1,s2,r,method):
 if method=='rms':
  s=np.sqrt((1-r)*s1*s1+r*s2*s2);s1=s2=s
 elif method=='inner':s2=s1
 elif method=='outer':s1=s2
 elif method.startswith('sigma'):
  s1=s2=np.full(len(mu),float(method[5:]))
 elif method not in ('blend','noUpdate'):raise KeyError(method)
 m=mu[:,None]-np.log(limits[None])
 p=ndtr(m/s1[:,None])
 p=p+(ndtr(m/s2[:,None])-p)*r[:,None]
 score=np.linalg.norm(mult*np.sqrt(np.maximum(p*(1.-p),0)),axis=1)
 return p,score
def pilot(mu,sd1,sd2,j,truth,nu,method):
 if not len(j) or method=='noUpdate':return mu,sd1,sd2
 x=np.clip((np.log(truth)-mu[j])/sd1[j],-4.,4.)
 center=x.sum()/(nu+len(j))
 fact=np.sqrt((nu*(1+center**2)+np.sum((x-center)**2))/(nu+len(j)))
 return mu+sd1*center,sd1*fact,sd2*fact
def allocation_rule(w,levels,nom,spec,h,guard,jrng,method,solve,nu=8.,n0=6):
 mu,sd1,sd2,r=spec;n=len(mu)
 W=w[:,None]/nom
 p,score=choose(levels,W,mu,sd1,sd2,r,method)
 forced=np.asarray(guard,dtype=int)[:h-1]
 score[forced]=-1.
 extra=np.argsort(-score,kind='stable')[:max(min(n0,h-1)-len(forced),0)]
 I=np.r_[forced,extra]
 obs=np.array([solve(int(j))for j in I])
 m,s,t=pilot(mu,sd1,sd2,extra,obs[len(forced):],nu,method)
 p,score=choose(levels,W,m,s,t,r,method)
 take=np.ones(n,bool);take[I]=False
 pi=np.ones(n);pi[take]=allocation(score[take],h-len(I),.03)
 # Draw the final set only from the precomputed inclusion probabilities.
 plan=phaseplan(pi,np.arange(n))
 other=np.setdiff1d(draw(plan,jrng),I)
 Y2=np.array([solve(int(i))for i in other])
 ids=np.r_[I,other]
 assert len(ids)==len(np.unique(ids))==h
 y=np.r_[obs,Y2]
 F=y[:,None]>=levels
 P=(w@p+(w[ids]/pi[ids])@(F-p[ids]))/n
 return dict(estimate=P,ids=ids,p=p,pi=pi,plan=plan,HF=y)
def score_run(q,w,levels,y):
 # Post hoc validation. Only after the requested sample has been returned.
 F=y[:,None]>=levels
 p=q['p'];ix=q['ids'];pi=q['pi'];phase=q['plan']
 full=w@F/len(y)
 e=w[:,None]*(F-p)/len(y)
 var,ds,err=moments(phase,e,pi,True)
 assert np.max(abs(ds@err))<1.e-10
 outside=np.abs(err)>full*.05
 return dict(full=full,answer=q['estimate'],var=var,err5=ds@outside,
             n_guard=int(np.sum(pi==1.)),minpi=pi.min(),max_err=np.max(abs(err),0),
             mis=(F!=(p>=.5)).sum(0),corrected=(F[ix]!=(p[ix]>=.5)).sum(0),
             pi=pi[ix],p=p[ix],ids=ix)
def evaluate(w,levels,nom,spec,h,forced,start,method,y):
 calls=[]
 def callback(j):
  if j in calls or len(calls)>=h:raise ValueError('unexpected query')
  calls.append(j);return y[j]
 q=allocation_rule(w,levels,nom,spec,h,forced,start,method,callback)
 np.testing.assert_array_equal(calls,q['ids'])
 return score_run(q,w,levels,y)
def osc_spec(lf,nn,aligned,option='order'):
 a=np.log(aligned)
 d=np.log(aligned/lf)
 if option=='order':
  # A shared fourth-order truncation scale. The mismatch also includes movement of the peak among nodes.
  mu=a+.5*d/((640/256)**4-1.)-.00006
  s=.000052+.004*np.abs(d)
  broad=s*3.25
  prob=np.minimum(.45,.035+.10*(d/.024)**2)
 elif option=='unshifted':
  mu=a.copy();s=np.full_like(d,.00009);broad=s*3.5;prob=np.full_like(s,.08)
 else:raise ValueError(option)
 return mu,s,broad,prob
