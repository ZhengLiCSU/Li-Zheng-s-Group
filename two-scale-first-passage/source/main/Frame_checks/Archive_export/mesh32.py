"""Summarize pathwise time-integration, forcing and reporting effects separately."""
from pathlib import Path
import csv, numpy as np,sys
def paired(root):
 import temporal_check as m
 m.init()
 raw=[]
 for j in range(1024):
  with np.load(root/'grid_check'/f'paired{j:05}.npz') as f:
   assert int(f['index'])==j
   g,b=divmod(j,128)
   if b==0:source=dict(np.load(root/'archive/validation'/f'in{g}.npz'))
   ij=slice(b*64,b*64+64)
   np.testing.assert_array_equal(source['w'][ij],f['w'])
   if b==0:
    z=source['z'][0]
    np.testing.assert_allclose(m.path(z,1)[0],f['y'][0],rtol=1.e-9)
    for k in ['polygonal','harmonic']:
     np.testing.assert_allclose(m.path(z,2,k),f[k][0],rtol=1.e-9)
   a=np.stack([f['y'],f['polygonal'][:,0],f['polygonal'][:,1],f['harmonic'][:,0],f['harmonic'][:,1]],0)
   assert np.isfinite(a).all() and f['w'].shape==(64,3)
   raw.append(np.c_[f['w'],(a.max(2)>=1.).T])
 np.save('grid.npy',np.array(raw))
def report():
 d=np.load('grid.npy')
 u=np.einsum('gik,gij->gkj',d[:,:,3:],d[:,:,:3])/64
 rng=np.random.default_rng(724536)
 bs=np.concatenate([rng.multinomial(1024,np.full(1024,1/1024),256)@u.reshape(1024,15)/1024 for _ in range(80)]).reshape(-1,5,3)
 lines=[]
 for i,j,what in [(0,1,'integration'),(1,2,'reporting'),(1,3,'forcing'),(3,4,'reporting_harmonic'),(0,4,'total_harmonic')]:
  diff=(u[:,j]-u[:,i]).mean(0)
  bounds=np.percentile(bs[:,j]-bs[:,i],[2.5,97.5],0)
  r=100*diff/u[:,i].mean(0)
  ci=np.percentile(100*(bs[:,j]-bs[:,i])/bs[:,i],[2.5,97.5],0)
  print(what,r,ci,flush=True)
  for k,v in enumerate((50,45,40)):lines.append([what,v,u[:,i,k].mean(),u[:,j,k].mean(),diff[k],*bounds[:,k],r[k],*ci[:,k]])
 with open('mesh.csv','w',newline='')as f:
  w=csv.writer(f);w.writerow('stage median p0 p1 difference low high pct pct_low pct_high'.split());w.writerows(lines)
if __name__=='__main__':
 if len(sys.argv)>1:paired(Path(sys.argv[1]))
 report()
