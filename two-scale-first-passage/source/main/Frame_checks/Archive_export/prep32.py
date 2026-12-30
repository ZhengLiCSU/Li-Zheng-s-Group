from pathlib import Path
import numpy as np
def av(key,a=0,b=20):
 return np.mean([np.load(f'dev/g{j}.npz')[key] for j in range(a,b)],axis=0)
np.savez('gram.npz',scale=[np.load(f'dev/pilot{j}.npz')['theta']for j in range(16)],tr=av('gram',0,16),va=av('gram',16),full=av('gram'),tp=av('pen',0,16),vp=av('pen',16),pen=av('pen'),settings=[(n,h)for n in (2048,4096,8192)for h in (32,64)],**{'m'+str(k):av('m'+str(k))for k in [1,2,4,8,16,32]})
import core32
core32.reestimate()
