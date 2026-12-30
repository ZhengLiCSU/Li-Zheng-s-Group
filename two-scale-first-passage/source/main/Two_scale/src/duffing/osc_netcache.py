"""Cache the published gated 65-point input and signed neural-network prediction.
The gate and all decisions precede access to HF data. Cache only the active outputs.
"""
from osc_screen import *
from time import perf_counter
def npth(key,j):return W/key.replace('_lf','_net')/f'group{j:04d}.npz'

def net(key,j,lf):
 d=np.load(npth(key,j));v=lf.copy();v[d['ids']]=d['pred']
 A=np.zeros(len(lf),bool);A[d['ids']]=True
 return v,A
