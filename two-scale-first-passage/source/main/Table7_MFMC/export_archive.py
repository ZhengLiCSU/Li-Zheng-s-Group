"""Optional export from the large, private frame archives. The statistical audit uses the exported arrays only."""
from pathlib import Path
import csv, hashlib, itertools, sys, time
import numpy as np
from nested_frame import N, moments, groups, data
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]); out=Path(sys.argv[2])
def development(j):
 records=[]
 for i in [2*j,2*j+1]:
  with np.load(root/'archive'/'joint'/f'in{i}.npz')as t,np.load(root/'archive'/'four'/f'joined{i}.npz')as m:
   records.append([t['z'],t['w'],m['y'][0],m['features'][0],t['peak']])
 z,w,y,F,lo=(np.concatenate(a)for a in zip(*records))
 with np.load(root/'W10'/f'dev{j:02}.npz')as b:
  ids=b['ids']
  w=w/b['adjust'][:,None]
  for m,k in zip((z,w,y,F,lo),('z','w','y','F','peak')):m[ids]=b[k]
  up=b['upper_peak']
 with np.load(root/'W17'/f'study_108562_16_{j:03d}.npz')as c:np.testing.assert_array_equal(z[:,:6],c['z'])
 return z,w,y,F,lo,up
def evaluation(g,i):
 src='check18'if g==512 else'check19'
 blocks=[]
 for j in range(i*32,i*32+32):
  with np.load(root/'W18'/src/f'b_{j:05d}.npz')as db:
   assert int(db['piece'])==j and str(db['source'])==src
   assert np.array_equal(db['seed'],[175413951,162864139 if g==512 else 84911906,114359,j])
   x=db['z']
   assert hashlib.sha256(x.tobytes()).hexdigest()==str(db['z_id'])
   assert np.max(db['diag'][:,2])<1.e-10
   blocks.append([x,*[db[u]for u in ['w','y','F','v_peak','u_peak']]])
 return [np.concatenate(a)for a in zip(*blocks)]
def task(job):
 g,i=job
 z,w,y,F,lo,up=development(i) if g==20 else evaluation(g,i)
 a,b=data(w,y,F,lo,up)
 x=np.stack((w[:,0],w[:,1],w[:,2],a,y.max(1),F[:,:,0].max(1)))
 assert x.shape==(6,N) and x.dtype==np.float64 and np.isfinite(x).all()
 np.testing.assert_array_equal(np.c_[w*(x[4]>=1)[:,None],w*(x[5]>=1)[:,None]],b)
 zh=hashlib.sha256(z.tobytes()).hexdigest()
 return i,zh,x,[moments(groups(a,b,k))for k in (1,8)]
def run():
 start=time.perf_counter()
 out.mkdir(parents=True,exist_ok=True)
 seen=set(); rows=[]
 with ProcessPoolExecutor(2)as pool:
  for g in (20,512,768):
   with np.load(here/'data'/('nested_design.npz' if g==20 else f'nested_{g}.npz'))as old:
    ids=old['hash_id'] if g!=20 else None
    ref=[old[('dev'if g==20 else 'mom')+str(k)]for k in (1,8)]
   for i,zh,x,moms in pool.map(task,((g,k) for k in range(g)),chunksize=3):
    if i%40==0:
     path=out/f'inputs_{g}_{i:04d}.npy'
     mm=np.lib.format.open_memmap(path,mode='w+',shape=(min(40,g-i),6,N),dtype='<f8')
    mm[i%40]=x
    if i%40==39 or i==g-1:mm.flush();del mm
    assert zh not in seen
    seen.add(zh)
    if ids is not None:assert zh==ids[i]
    for est,r in zip(moms,ref):np.testing.assert_array_equal(est,r[i])
    rows.append((g,i,zh,hashlib.sha256(x.tobytes()).hexdigest()))
    if i%64==63 or i==g-1:print(g,i+1,round(time.perf_counter()-start,2),flush=True)
 with (out/'row_checks.csv').open('w',encoding='utf-8',newline='')as f:
  w=csv.writer(f);w.writerow(['groups','group_id','original_input_sha256','exported_matrix_sha256']);w.writerows(rows)
 print('Distinct groups',len(seen),'matching moments for every group')
if __name__=='__main__':run()

