from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"Two_scale"/"src"/"frame"))
"""Real online run; all calculations use one fresh proposal seed and one thread."""
from newframe import *
from time import perf_counter as stamp
import frame_screen18 as screen,inspect
# No auxiliary events or angular predictions for nested MFMC.
def skip_aux():
 source=inspect.getsource(screen.block)
 assert source.count('if K.any():')==1
 exec(source.replace('if K.any():','if R and K.any():'),screen.__dict__)
def work():
 skip_aux()
 engine=t.Plane();net=t.FineNet(100)
 seed=[508412671,400]
 z,*_=screen.generate_inputs([508412671,399],128,16,step=128)
 t.peaks(engine.simulate(z[0]));net.both(z[0]);t.slices(z[:8],2)
 res={}
 for name,aux in [('projection',16),('nested',0)]:
  dest=Path(name+'.npz')
  if dest.exists():continue
  start=stamp()
  z,w,v,U,rep,L,info=screen.generate_inputs(seed,M,aux,step=128,with_L=False)
  elapsed=stamp()-start
  print(name,elapsed,flush=True)
  np.savez(dest,z=z,w=w,rep=rep,secs=elapsed,**{'v_'+k:item for k,item in v.items()},**{'u_'+k:item for k,item in U.items()})
if __name__=='__main__':work()
