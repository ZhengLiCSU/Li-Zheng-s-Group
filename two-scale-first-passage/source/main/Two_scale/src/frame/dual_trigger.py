"""Two spatial regions in the response excursion proposal, conditional on the six environmental variables.
Each component is an EXACTLY normalised count of upcrossings at a chosen response threshold.
A secondary displacement gradient is included in both one- and two-width proposals.
"""
from joint_frame import *
from upper_response import matrices as upper
from transfer import matrices
from condlaw import rectangles,project,proxy
from sample_joint import read_design,sample,get,MEANS,ratio
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
S7=D/'W7'
def bundle(mu,A,lev):
 # measure built using rows which survive the small-mass mask
 return rectangles(mu,A,lev)
def stats(u,mu,A,data,level=1.):
 x=mu+np.einsum('nfkl,nl->nfk',A,u[:,6:])
 g=np.concatenate([x>=level,x<=-level],axis=1)
 g[:,:,1:]=g[:,:,1:]&(~g[:,:,:-1])
 L=data[-1]
 o=(g&(L>0.)).sum(2);s=L.sum(2);M=s.sum(1)
 h=np.where(M>1e-8,o.sum(1)/np.maximum(M,1e-8),1.)
 t=np.argmax(abs(x),axis=2)
 sign=np.sign(np.take_along_axis(x,t[:,:,None],axis=2)[:,:,0])
 return dict(obs=o,exp=s,peak=abs(x).max(2),time=t,sign=sign,hit=h)
def extra(z,step=64):
 out={}
 for k in range(0,len(z),step):
  x=z[k:k+step]
  m,a=upper(x)
  r=stats(x,m,a,bundle(m,a,1.))
  for key,item in r.items():out.setdefault(key,[]).append(item)
 return {k:np.concatenate(a)for k,a in out.items()}
def choose_wide(a,b,alpha=1.):
 # relative expected number of entries under each trigger
 rate=a['exp'].sum(1);high=b['exp'].sum(1)
 u=alpha*high/(rate+alpha*high+1.e-10)
 return np.where(high<=1.e-8,0.,np.minimum(.75,u))
def density(v,b,alpha=1.):
 p=choose_wide(v,b,alpha)
 return (1.-p)*v['hit']+p*b['hit']

def cache(j):
 path=S7/f'dev{j:02d}.npz'
 if path.exists():return j,0.
 t=time.monotonic()
 with np.load(D/'archive'/'joint'/f'in{j}.npz') as inp:z,w=inp['z'],inp['w']
 e=extra(z)
 g=ratio(z,read_design(D/'outer_law.npz')[0])
 m=w[:,0]*np.exp(-z[:,0]*MEANS[0]+.5*MEANS[0]**2)
 save(path,**e,outer_weight=g*m)
 return j,time.monotonic()-t
