"""Draw and score the auxiliary upper-storey excursion branch. The two bandwidth arms
always receive exactly the same channels. Changed rows can be simulated independently."""
from dual_trigger import *
from condlaw import exchange
from sample_joint import candidates
def fraction(v,U,factor=.25):
 a=v['exp'].sum(1);b=U['exp'].sum(1)
 return np.where(b>1.e-8,np.minimum(.4,factor*b/np.maximum(a+factor*b,1.e-80)),0.)
def gain(v,q,u,f):
 # q is g(e) phi(z) / q0(z)
 return 1.+.95*.94*q*f*(u['hit']-v['hit'])
def coverage(z,step=128):
 omega=ratio(z,read_design(D/'outer_law.npz')[0])
 a=proxy(z)
 return omega,.05*a[0]+.95*.06*a[4]
def apply(z,fresh,seed,factor=.25):
 """For each row introduce a branch independent of the primary conditional draw.
 The projected seed of the added branch is independent of that draw."""
 t=np.random.default_rng([*seed,60728572])
 orig=z.copy();i=t.random(len(z));e=t.random((len(z),3));eta=t.normal(size=(len(z),32))
 a=exchange(orig);b=extra(orig)
 f=fraction(a,b,factor)
 j=np.flatnonzero(fresh&(i<f))
 for l in range(0,len(j),64):
  ix=j[l:l+64]
  r=z[ix].copy();r[:,6:]=eta[ix]
  m,M=upper(r);project(r,m,M,bundle(m,M,1.),np.ones(len(r),bool),e[ix])
  orig[ix]=r
 if len(j):
  for new,old in [(exchange(orig[j]),a),(extra(orig[j]),b)]:
   for key in old:old[key][j]=new[key]
  assert np.all(b['hit'][j]>0.)
 g,base=coverage(orig)
 q=base+.95*.94*g*((1.-f)*a['hit']+f*b['hit'])
 w=np.exp(orig[:,:1]*MEANS-.5*MEANS**2)/q[:,None]
 assert np.allclose(f,fraction(a,b,factor),rtol=1.e-11)
 return orig,w,a,b,j,f
def pilot(n,seed,factor):
 z,w,v=candidates(n,seed,'joint')
 orig,W,a,b,j,f=apply(z,~(v['original']|v['ref']),seed,factor)
 print('samples changed',len(j),'of',len(z),f.mean(),'average density ratio BW')
 mask=np.ones(len(z),bool);mask[j]=False
 old=extra(z);r=ratio(z,read_design(D/'outer_law.npz')[0])/v['whole']
 g=gain(v,r,old,f)
 np.testing.assert_allclose(w[mask]/g[mask,None],W[mask])
 print(g.min(),g.max(),g.mean(),'counted inputs',(a['obs'].sum(1)>0).sum(),(b['obs'].sum(1)>0).sum(),((a['obs'].sum(1)==0)&(b['obs'].sum(1)>0)).sum())
 print('mean weights × union',(W*(np.maximum(a['peak'],b['peak']).max(1)[:,None]>=1.)).mean(0))
