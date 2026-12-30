"""A coarse and a fine length in the predicted response field.
Both lengths are selected before the deployed sample. The fallback indicator and
the post-update conditional draw retain support for displaced crossings.
"""
from dual_fit import *
def ctl(g,comb):
 # Signed combinations of auxiliary *probabilities* need not be probabilities.
 Vc=[];Mc=[]
 for k,(i,a,j,b)in enumerate(comb):
  Vc.append(np.stack([g.c[:,k],V[int(i),:,k],V[int(j),:,k]],1))
  Mc.append(g.a[k]+a*(MEAN[int(i),k]-g.a[k])+b*(MEAN[int(j),k]-g.a[k]))
 return np.stack(Vc),np.array(Mc)

def settings(g,p,both=True):
 choices=[]
 for label in ['single','two']:
  co=np.stack([v[label]for v in p])
  choices.append((*ctl(g,co),co))
 single,dual=choices
 a=[(None,0,0,0,'direct'),(None,0,0,1,'new'),(single,1,1,1,'new'),(dual,1,1,1,'new')]
 if both:a+=[(dual,0,1,1,'new'),(dual,1,0,1,'new'),(single,1,1,1,'small'),(dual,1,1,1,'small'),(single,1,1,1,'original'),(dual,1,1,1,'original')]
 return a

def policy(g,m,by,phase=.5):
 cfg={}
 for h in (32,64):
  p=[slopes(g,k,m,phase,'boundary',8781,(h,)if by else (32,64))for k in range(3)]
  cfg[h]=settings(g,p)
 return cfg
