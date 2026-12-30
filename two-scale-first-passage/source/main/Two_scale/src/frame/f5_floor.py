"""Additional challenge by a one-width kernel with a flexible, margin-independent background."""
from fc_opt import D,json,extract,covars,protect,nom,allocate_weighted,njit,allocation,minimize,np,sys,time,lru_cache
M=16384
ns=(2048,4096,8192)
dest=D/'crossing_width'/'plateau'
@lru_cache(None)
def bank():
 f=json.loads((D/'crossing_width'/'full1.json').read_text())
 return {(round(a['frac']*M),a['alloc']):a for a in f if a['cal']==4}
@njit(cache=True)
def calc(x,a,double,kind,cols,boost,out,flat):
  # Each component is a kernel in standardised log distance, including its spatial envelope.
 M=len(x);K=1+double
 A=a[:K*cols].reshape(K,cols)
 gamma=0. if kind not in(1,3) else np.exp(a[-2])
 score=np.empty(M)
 for i in range(M):
  v=0.
  for k in range(K):
   s=A[k,0]+(A[0,0] if k>0 else 0.)
   b=A[k,1]
   for t in range(cols-2):s+=a[K*cols+double+t]*min(3.,max(-3.,x[i,t+1]))
   l=x[i,1] if not boost else 0.
   if boost:
    for t in range(2,cols):l+=x[i,t-1]*A[k,t]
   if k>0:l+=a[K*cols+k-1]
   width0=np.exp(s)
   z=(x[i,0]-b)/width0
   if flat and k==K-1:
    val=l;der=0.;term=0.;ab=1.
   elif kind==0:
    val=l-.5*z*z;der=z
   elif kind==1:
    val=l-.5*(1+gamma)*np.log1p(z*z/gamma);der=(1+gamma)*z/(gamma+z*z)
   elif kind==3:
    ab=np.sqrt(z*z+1.e-5);term=ab**gamma;val=l-term;der=gamma*z*term/(z*z+1.e-5)
   else:
    ab=np.sqrt(z*z+1.e-5);val=l-ab;der=z/ab
   val=np.exp(min(60.,val));v+=val
   out[k,0,i]=val
   out[k,1,i]=der*z
   out[k,2,i]=der/width0
   if kind==3:out[k,3,i]=-gamma*term*np.log(ab)
   if kind==1 and not (flat and k==K-1):out[k,3,i]=-.5*gamma*np.log1p(z*z/gamma)+.5*der*z
  score[i]=v
 return score
@njit(cache=True)
def obj(a,x,C,E,H,double,kind,cols,boost,cost,prior,flat):
 out=np.zeros((1+double,4,len(x)))
 score=calc(x,a,double,kind,cols,boost,out,flat)
 eps=np.exp(a[-1]);low=eps*H/C.sum()
 p=allocate_weighted(score,C,H,eps)
 g=np.zeros(len(a))
 ss=loss=pu=0.
 for i in range(len(p)):
  b=p[i];loss+=E[i]*(1./b-1.)
  if b>low*(1.+1.e-10) and b<1.:
   ss+=E[i]/b;pu+=C[i]*b
 g0=ss/max(pu,1.e-35)
 imax=np.argmax(score)
 cut=1.e-36*max(score[imax],1.e-63)
 for ii in range(len(p)):
  if p[ii]==1.:continue
  v=(p[ii]*C[ii]*g0-E[ii]/p[ii])/loss
  if p[ii]<=low*(1.+1.e-10):
   g[-1]+=v;continue
  i=ii if score[ii]>=cut else imax
  if score[i]<cut:continue
  for k in range(1+double):
   t=v*out[k,0,i]/max(score[i],1.e-180)
   off=k*cols
   g[off]+=out[k,1,i]*t
   g[off+1]+=out[k,2,i]*t
   if boost:
    for f in range(2,cols):g[off+f]+=t*x[i,f-1]
   if k>0:
    g[0]+=out[k,1,i]*t;g[(1+double)*cols+k-1]+=t
   for f in range(cols-2):g[(1+double)*cols+double+f]+=out[k,1,i]*t*min(3.,max(-3.,x[i,f+1]))
   if kind in (1,3):g[-2]+=out[k,3,i]*t
 diff=a-prior
 return np.log(loss)+np.sum(cost*diff*diff),g+2.*cost*diff

def rawscore(x,law):
 a=np.array(law['a'])
 return calc(x,a,law['K']-1,law['kind'],law['cols'],True,np.zeros((law['K'],4,len(x))),law['flat'])
def density(z,w,peak,m,s,n,q,law):
 x=covars(z,w,peak,m,s,law['cols']-1)
 keep=protect(z,w,peak)
 if q is None:q=np.ones(len(z))
 h=n/M*q.sum()
 if q[keep].sum()>=h:keep[:]=False
 p=np.ones(len(x))
 p[~keep]=allocate_weighted(rawscore(x[~keep],law),q[~keep],h-q[keep].sum(),np.exp(law['a'][-1]))
 assert abs(q@p-h)<2.e-7 and p.min()>0 and p.max()<=1.
 return p
@lru_cache(None)
def training(n):
 z,w,peak,m,s,Q,B,A,L,Y=extract(0)
 beta=np.array(bank()[n,1]['model']['coef'][:3])
 x=covars(z,w,peak,m,s,7)
 ok=~protect(z,w,peak)
 xx=x[ok];c=Q[ok]
 H=Q.sum()*n/M-Q[~ok].sum()
 W=w/nom
 E=Q*(Y*(1.-Y)*np.mean(W**2,axis=1)+np.mean((W*(Y-A)[:,None]-(W@beta)*L[:,None])**2,axis=1))
 e=E[ok]
 bins=[np.round(6*np.arcsinh(xx[:,0]*5)),np.round(xx[:,1]*2),np.round(xx[:,2]*1.5),np.minimum(3.,np.round(np.exp(xx[:,3]))),xx[:,4],np.round(xx[:,5]),np.round(xx[:,6])]
 _,j=np.unique(np.column_stack(bins),axis=0,return_inverse=True)
 C=np.bincount(j,weights=c)
 En=np.bincount(j,weights=e)
 x0=np.stack([np.bincount(j,weights=a*c)/C for a in xx.T],1)
 return np.ascontiguousarray(x0),C,En,H,(z,w,peak,m,s,n,Q),E
def seed(fam,flat,kind,i):
 K=1+int(fam!=0)+int(flat)
 cols=8
 base=[1.,0.]+[0.]*(cols-4)
 low=[(0.,2.4)]+[(-2.3,2.3)]*(cols-3)
 start=[0.,0.]+base
 a=[[-1.3,-.7,2.8,-1.8][i],[.1,.0,22.,.05][i]]+base
 b=[(-3.,7.5),(-10.,240.)]+low
 if fam:
  start+=[5.,40.]+base
  a+=[[6.6,5.3,4.2,7.6][i],[85.,.0,20.,140.][i]]+base
  b+=[(np.log(1.5),9.),(-10.,300.)]+low
  if fam==2:b[cols]=(0.,0.)
  if fam==3:b[1]=(0.,0.);b[cols+1]=(0.,0.)
 if flat:
  start+=[0.,0.]+base;a+=[0.,0.]+base
  b+=[(0.,0.),(0.,0.)]+low
 for k in range(K):
  a[k*cols+3]=[.2,.1,.5,.4][i] if k==0 else .35
  a[k*cols+4]=[.6,.9,.25,.25][i]if k==0 else .6
 if fam:
  start+=[-1.5];a+=[[-2.,-3.5,-.3,-1.][i]];b+=[(-13.,7.)]
 if flat:
  start+=[-2.];a+=[[-2.,-3.,-1.,-4.][i]-(1. if fam else 0.)];b+=[(-15.,7.)]
 b+=[(-.9,.9)]*(cols-2);start+=[0.]*(cols-2);a+=[0.]*(cols-2)
 if kind==1:b+=[(-3.,5.)];start+=[.65];a+=[[.5,1.5,-1.5,2.][i]]
 if kind==3:b+=[(-2.5,1.2)];start+=[-.25];a+=[[-.6,-1.9,.25,.5][i]]
 b+=[(-7.,-.02)];start+=[-2.];a+=[[-2.,-1.,-3.,-1.5][i]]
 cost=np.zeros(len(a))
 for j in range(K):cost[j*cols+2:j*cols+cols]=.0006
 cost[K*cols+K-1:K*cols+K-1+cols-2]=.0014
 return np.clip(a,*np.array(b).T),b,(K-1,kind,cols,True,cost,np.array(start),flat)
def calibrate(n,fam,flat,kind,count=3):
 x,C,E,H,full,E0=training(n)
 cand=[]
 for i in range(count):
  a,b,p=seed(fam,flat,kind,i)
  def f(a):return obj(a,x,C,E,H,*p)
  r=minimize(f,a,method='L-BFGS-B',jac=True,bounds=b,options={'ftol':1.e-10,'maxiter':115})
  law=dict(n=n,fam=fam,flat=flat,kind=kind,K=p[0]+1,cols=p[2],a=r.x.tolist(),loss=float(r.fun))
  rho=density(*full,law)
  law['full_loss']=float(E0@(1./rho-1.))
  cand.append(law)
 return min(cand,key=lambda a:a['full_loss'])
def test():
 x,C,E,H,full,E0=training(2048)
 print('bins',len(x),len(E0),H,flush=True)
 for kind in [0,1,3]:
  for fam,flat in [(0,False),(0,True),(1,True),(1,False)]:
   a,b,p=seed(fam,flat,kind,0)
   def f(a):return obj(a,x,C,E,H,*p)
   v,g=f(a)
   rng=np.random.default_rng([5611,fam,kind]);d=rng.normal(size=len(a))
   for j,(l,h)in enumerate(b):
    if l==h:d[j]=0.
   h=5.e-7
   numerical=(f(a+h*d)[0]-f(a-h*d)[0])/(2*h)
   print(kind,fam,flat,round(numerical,7),round(g@d,7),flush=True)
   np.testing.assert_allclose(numerical,g@d,atol=2.e-5,rtol=2.e-4)
def train(n):
 t0=time.time()
 rows=[]
 for fam,flat in [(0,True),(1,True),(0,False),(1,False),(2,True),(3,True)]:
  for kind in [1,0,3]:
   r=calibrate(n,fam,flat,kind)
   rows.append(r)
   print(n,fam,flat,kind,'score',round(r['full_loss'],6),'sec',round(time.time()-t0,1),flush=True)
   (dest/f'cal{n}.json').write_text(json.dumps(rows))
