from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"Two_scale"/"src"/"frame"))
"""Single-process online calibration. No group in this file is used for error estimation."""
import frame_online18 as t
import frame_screen18 as s
import time, numpy as np, json
from pathlib import Path
p=Path('cal')
p.mkdir(exist_ok=True)
clock=time.perf_counter
aux=0.
def instrument(name):
 original=getattr(s,name)
 def measure(*a,**kw):
  global aux
  start=clock()
  out=original(*a,**kw)
  aux+=clock()-start
  return out
 setattr(s,name,measure)
for name in ['replicas','replicas_count']:instrument(name)
def one(k,count):
 global aux
 aux=0.
 t0=clock()
 z,w,v,U,rep,_,info=s.generate_inputs([490369123,k],count,16,step=128,with_L=False)
 t1=clock()
 d=t.screening(z,w,v,U,2048)
 X=t.columns18(z,w,v,rep,t.modelset(2),16)
 t2=clock()
 net=t.FineNet(100);plane=t.Plane()
 t3=clock()
 ll=t.slices(z[:min(count,2048)],2).mean(1)
 t4=clock()
 F=np.array([t.signals(*net.both(r)) for r in z[:min(count,4096)]])
 t5=clock()
 Y=np.array([t.peaks(plane.simulate(r)) for r in z[:min(count,256)]])
 t6=clock()
 timing=dict(n=count,screen=t1-t0,aux_part=aux,project=t2-t1,init=t3-t2,angular=t4-t3,nn=t5-t4,hf=t6-t5)
 print(timing,flush=True)
 if k:
  (p/f'times{k}.json').write_text(json.dumps(timing))
  np.savez(p/f'pilot{k}.npz',z=z,w=w,rep=rep,S=d['S'],J=d['j'],F=F,y=Y,L=ll,**{'v_'+a:b for a,b in v.items()},**{'u_'+a:b for a,b in U.items()})
if __name__=='__main__':
 one(0,128)
 one(1,16384)

