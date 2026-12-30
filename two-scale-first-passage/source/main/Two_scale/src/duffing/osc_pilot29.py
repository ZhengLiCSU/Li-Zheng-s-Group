"""Direction-specific profiles using the same predicted conditional probabilities.
The amplitude map is chosen before evaluating any measured response."""
from osc_mesh28 import *
D29=X/'D29'
def centers29(x,q,style=0):
 v=x[:,:3].copy()
 if style in [1,2]:
  a,_=evaluate23(-1,x,np.empty((len(x),0)),q)
  aw=np.log(np.maximum(1.e-8,a*q[:,None]))
  v=.4*v+.6*np.clip(aw,v-1,v+1)
 s=invert(np.clip((np.exp(v)*nom).ravel(),1.e-9,.1)).reshape(-1,3)
 return s
def guides29(c0,m,margin=.30,tau=.8):
 # Place knots around predicted excursion amplitudes with a lower bound on spacing.
 x,y,z=c0.T
 midp=(x+z)/2.
 z0=.55*(z-x)+2.0*margin
 w=np.clip(.5*(z-x)+margin,.5*(m+1)/16.,1.9)
 p0=np.clip(midp,1.5+w,5.5-w)
 y=np.clip(y,p0-.38*w,p0+.38*w)
 u=np.linspace(-1.,1.,m)
 a=(1.-abs(u))[None,:]
 s=p0[:,None]+w[:,None]*u+tau*(y-p0)[:,None]*a
 b=np.rint((s-1.5)*16.).astype(int)
 for k in range(1,m):b[:,k]=np.maximum(b[:,k],b[:,k-1]+1)
 b[:,-1]=np.minimum(b[:,-1],64)
 for k in range(m-2,-1,-1):b[:,k]=np.minimum(b[:,k],b[:,k+1]-1)
 assert np.diff(b,axis=1).min()>=1 and b.min()>=0 and b.max()<=64
 return b
def projection29(y,G):
 L=np.c_[y[:,0]-.45*(G[:,0]-1.5),y,y[:,-1]+.45*(5.5-G[:,-1])]
 V=np.c_[np.full(len(y),1.5),G,np.full(len(y),5.5)]
 return weighted_profile(L,V,np.ones(len(G)))/nom
def small(seed,n):
 a=read23(seed,0,n);v=a['z'];q=a['q']
 b0,_=evaluate23(-1,v,np.empty((len(q),0)),q)
 t=a['t']*q[:,None]
 print('pre',np.percentile(centers29(v,q),[1,10,25,50,75,90,99],axis=0).round(3),flush=True)
 for k in [30,44,58,64]:
  ix=grids()[k];m=len(ix)
  s=np.broadcast_to(ix,(len(q),m));g=projection29(a['f'][:,ix],KNOTS[s])
  cc=evaluate23(k,v,a['f'][:,ix],q)[0]*q[:,None]
  def risk(x):
   d=(x-t)/q[:,None]/ref0
   return round(np.mean(np.sqrt(np.mean(d*d,1))),5)
  print('fixed',m,'prior,plain,trained',risk(b0*q[:,None]),risk(g),risk(cc),flush=True)
  c=centers29(v,q,0)
  for margin in [.16,.29,.40]:
   j=guides29(c,m,margin)
   z=projection29(np.take_along_axis(a['f'],j,axis=1),KNOTS[j])
   print('guided',m,margin,'plain,blended',risk(z),risk(.85*z+.15*b0*q[:,None]),flush=True)
