"""Matched, prospective plane-frame study. Archived design inputs only, all responses recomputed."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,time,json,sys,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
L=Path(__file__).resolve().parents[1]
B=S=L
from residual import Net,Plane,peaks
O=L/'record'
def save(path,**kwargs):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**kwargs)
 os.replace(tmp,path)
def prepare():
 global frame
 frame=Plane()
def source(job):
 n,h,i=job
 return f'm{n}_h{h}_r{i:02d}.npz'
