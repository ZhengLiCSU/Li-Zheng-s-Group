from pathlib import Path
import numpy as np,time,json,os,sys
import frame_online18 as t
from frame_projection18 import columns,evalfit,DB,G
from Table7_MFMC.nested_frame import moments,conditional,groups,data,allocate
M=t.M
speeds=np.array([47.5,42.5,37.5])
def tilt(z,w):
 a=np.log(speeds/35.)/.12
 b=np.log(np.array([50.,45.,40.])/35.)/.12
 np.testing.assert_allclose(w[:,1:]/w[:,:1],np.exp((b[1:]-b[0])*z[:,:1]-.5*(b[1:]**2-b[0]**2)),rtol=1.e-10)
 return w*np.exp((a-b)*z[:,:1]-.5*(a*a-b*b))
def choose(z,q,v,n,h,d,s):
 return t.candidate(z,q*t.nom/s,v,n,h,d,'Single')
def features(z,w,v,r):
 return t.columns18(z,w,v,r,t.modelset(2),16)
ks=[1,2,4,8,16,32]
arms=['environment','harmonic','split']
