"""A priori trial settings, with deterministic thresholds and independent replication streams."""
from oscillator import solve
from experiment import (LIMITS,REFERENCE, EVENT,score,torch,network_output,trained_model)
from selection import loop, prepare, split
from samples import stamp
from time import perf_counter
import numpy as np
from pathlib import Path
import json
from functools import lru_cache
CP=(6,12,20,32,48,64)
BOUNDS=json.loads(Path('training_bounds.json').read_text())['z2']
CHECK=Path('results')
model=lru_cache()(trained_model)

def LF_and_NN(z):
 lf,coarse=solve(z,256,4)
 sparse=np.abs(coarse).max((1,2))
 use=np.min(np.abs(sparse[:,None]-LIMITS),1)<=EVENT['gate']
 peak=lf.copy()
 ss=score(lf,'LF')
 if use.any():
  peak[use]=network_output(model(),z[use],coarse[use])
  ss[use]=score(peak[use],'NN')
 return lf,peak,ss,use
def flagged(lf,peak):
 # A discrepancy between classifiers or a predicted peak within 10% of a limit.
 return np.any((np.abs(peak[:,None]/LIMITS-1.)<=.1)|
             ((lf[:,None]>=LIMITS)!=(peak[:,None]>=LIMITS)),axis=1)
def refined(z,lf,peak):
 mask=flagged(lf,peak)
 corrected=peak.copy()
 if mask.any():
  corrected[mask]=solve(z[mask],640)
 return corrected,mask
class Solver:
 """Recorded responses are hidden from selection until queried."""
 def __init__(self,y,align): self._truth=y; self.align=align; self.ids=[]; self.nn=0; self.guard=0
 def __call__(self,j):
  assert j not in self.ids
  self.ids.append(j)
  return self._truth[j]
 def local(self,z):
  lf,peak,_,use=LF_and_NN(z)
  self.nn+=use.sum()
  if self.align:
   peak,ref=refined(z,lf,peak)
   self.guard+=ref.sum()
  return np.log(peak[:,None]/LIMITS)
def go(z,w,y,proxy,scores,method,seeds,g,align,h=64):
 sol=Solver(y,align)
 u=np.random.default_rng(seeds+[0]).random(h)
 rng=np.random.default_rng(seeds+[1])
 weights=np.broadcast_to(w[:,None],(len(w),3))
 x=loop(z,weights,proxy,scores,h,method,sol,u,rng,BOUNDS,precomputed=g)
 assert len(sol.ids)==h
 x['n_local_nn']=sol.nn;x['n_local_align']=sol.guard
 return x
