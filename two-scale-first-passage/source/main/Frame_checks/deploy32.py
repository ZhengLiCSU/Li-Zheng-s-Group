from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"Two_scale"/"src"/"frame"))
"""Single-start timing check on one new wind sample, excluding disk IO."""
from test32 import *
from time import perf_counter as now
def read(p):
 with np.load(p+'.npz')as f:
  return f['z'],f['w'],{k[2:]:f[k]for k in f if k.startswith('v_')},{k[2:]:f[k]for k in f if k.startswith('u_')},f['rep'],float(f['secs'])
def run():
 fit=readfit();s=fit['s']; plan=dict(np.load('budget.npz'))
 out={}
 z,w,v,U,rep,cost=read('projection')
 warm=t.Plane();bn=t.FineNet(100)
 t.peaks(warm.simulate(z[1]));bn.both(z[1]);t.slices(z[:8],2)
 for j in (2,1):
  start=now()
  engine=t.Plane();net=t.FineNet(100)
  q=tilt(z,w);i=int(plan['arms'][j-1]);n,h=fit['settings'][i]
  B=fit['beta'][j:j+1,i]
  d,base=early(z,w,q,v,U,rep,n,h,s,B)
  def lf(I):return t.slices(z[I],2).mean(1),np.stack([t.signals(*net.both(r))for r in z[I]])
  def hf(i):return t.peaks(engine.simulate(z[i]))
  late,ids=later(z,w,q,v,d,n,h,lf,hf,B,s,237123)
  end=now()
  out[arms[j]]=dict(screen=cost,tail=end-start,total=cost+end-start,h=int(h),n=int(n),p=(base+late)[0].tolist(),hf=ids.tolist())
  print(arms[j],out[arms[j]]['total'],flush=True)
 assert out['harmonic']['hf']==out['split']['hf']
 while not Path('nested.npz').exists():time.sleep(4)
 zz,ww,v,U,_,cost=read('nested')
 np.testing.assert_array_equal(zz,z);np.testing.assert_array_equal(ww,w)
 start=now()
 engine=t.Plane();net=t.FineNet(100)
 q=tilt(z,w);k=int(plan['k']);key=np.maximum(v['peak'].max(1),U['peak'].max(1))
 ranks=np.argsort(key,kind='stable').reshape(k,-1)
 gen=np.random.default_rng(227637);est=np.zeros(3)
 for j in range(k):
  h,n=plan['H'][j],plan['N'][j]
  I=gen.permutation(ranks[j])[:n]
  Y=q[I[:h]]*np.array([t.peaks(engine.simulate(z[r])).max()>=1 for r in I[:h]])[:,None]
  X=q[I]*np.array([t.signals(*net.both(z[r]))[:,0].max()>=1 for r in I])[:,None]
  est+=(Y.mean(0)+plan['b'][j]*(X.mean(0)-X[:h].mean(0)))/k
 end=now()
 out['nested']=dict(screen=cost,tail=end-start,total=cost+end-start,h=int(plan['h']),n=int(plan['n']),p=est.tolist())
 print('nested',out['nested']['total'],flush=True)
 Path('measured.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
