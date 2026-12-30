"""A resolution check driven entirely by observable peak differences and threshold distances."""
from osc_design_eval import *
from osc_fast import solve as coarse
from time import perf_counter
def indicator(a):
 return np.min(abs(np.log(a[:,None]/th)),axis=1)
def trigger(lf,fine,ratio=.08):
 a=np.abs(np.log(fine/lf))
 m=indicator(fine)
 # A small margin and unusual sensitivity to resolution are independent reasons for checking.
 return (m<=.020+.25*a)|(a>.035)
def extend(key,j):
 outdir=W/key.replace('_lf','_guard2')
 outdir.mkdir(exist_ok=True)
 dst=outdir/f'group{j:04d}.npz'
 if dst.exists():return
 f=np.load(loc(key,j))
 x=f['z'];lf=f['lf'];coarse640=f['fine']
 keep=trigger(lf,coarse640)
 st=perf_counter()
 c=coarse(x[keep],1280,128)
 atomic(dst,index=np.flatnonzero(keep),u=c,elapsed=perf_counter()-st)
def get_aux(key,j,lf,s):
 out=W/key.replace('_lf','_guard2')/f'group{j:04d}.npz'
 if not out.exists():extend(key,j)
 Z=np.load(out);q=s.copy()
 H=np.zeros(len(q),bool);H[Z['index']]=True
 q[H]=Z['u']
 assert np.array_equal(H,trigger(lf,s))
 return q,H
def spec(lf,s,u,H,mode='rich'):
 mu,scale,wide,mix=osc_spec(lf,lf,s)
 # An RK4 correction at aligned reporting nodes.
 d=np.log(u/s)
 fine=np.log(u)+d/15.
 tau=np.maximum(2.e-6,.060*np.abs(d))
 if mode=='rich':
  mu=np.where(H,fine,mu)
  scale=np.where(H,tau,scale)
  wide=np.where(H,4*tau,wide)
  mix=np.where(H,.1,mix)
 elif mode=='aligned':
  mu=np.where(H,np.log(u),mu)
  scale=np.where(H,np.maximum(1.e-6,.075*np.abs(d)),scale)
  wide=np.where(H,scale*4,wide)
  mix=np.where(H,.08,mix)
 else:raise ValueError(mode)
 return mu,scale,wide,mix
def prepare(arg):
 key,j=arg
 f=np.load(loc(key,j));lf=f['lf'];s=f['fine']
 u,H=get_aux(key,j,lf,s)
 a,b,c,r=spec(lf,s,u,H)
 return j,H.sum(),indicator(np.exp(a)).min()
