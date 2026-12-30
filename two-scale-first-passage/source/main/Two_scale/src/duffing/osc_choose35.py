"""Stronger comparisons with a one-stage mesh optimized before observing amplitudes."""
from osc_posterior29 import *
import json
D35=X/'D35'
def options35():
 return [(k,s,g)for k in (24,28,32,36,40,44,48)for s in (.25,.45,.7)for g in (.1,.35)]
@njit(cache=True)
def onemesh(centers,k,sigma,guard):
 # Infill about predicted excursion locations, with two endpoints and capped density.
 output=np.empty((len(centers),k),dtype=np.int64)
 w=np.empty(63)
 for i in range(len(centers)):
  total=0.
  for j in range(63):
   t=KNOTS[j+1]
   ww=0.
   for l in range(3):
    d=(t-centers[i,l])/sigma
    ww+=np.exp(-.5*d*d)
   w[j]=ww;total+=ww
  for j in range(63):w[j]=guard+(1.-guard)*63.*w[j]/max(1.e-30,total)
  a=(k-2.)/63.
  for z in range(30):
   sq=0.;h=0
   for j in range(63):
    if a*w[j]>=1.:h+=1
    else:sq+=w[j]
   b=(k-2.-h)/sq
   if abs(a-b)<1.e-12:break
   a=b
  at=.501;cs=0.;p=1
  output[i,0]=0
  for j in range(63):
   cs+=min(1.,a*w[j])
   if cs>at:
    output[i,p]=j+1;at+=1.;p+=1
  assert p==k-1
  output[i,p]=64
 return output
def choices():
 return [('static',k,0,0)for k in range(len(static26()))]+[('prior',k,0,0)for k in range(len(options35()))]
