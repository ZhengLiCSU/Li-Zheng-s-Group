"""Fit and compare projections. Quantities in this file are in units of nominal levels.
Two auxiliary controls use independent, mathematically centered sources of information.
No nonlinear label enters a fitted coefficient."""
from frame_extra17 import *
from pathlib import Path
fields=['cos_192_120_16','gauss_192_145_16']
N0=np.array([.00243376196,.000424978956,3.11051958e-5])

def modelset(count):
 return [dict(np.load(W17/(f+'.npz')))for f in fields[:count]]
def loadone(j,src='study'):
 q=108562 if src=='study'else 204486
 fn=W17/f'{src}_{q}_16_{j:03d}.npz'
 with np.load(fn) as f:return dict(f)

def prior(src,n):
 data=[loadone(j,src)for j in range(n)]
 return {k:np.concatenate([d[k]for d in data])for k in data[0] if data[0][k].ndim}
