"""Upper-mode safeguards and probability calculations with common physical information.
The methods differ in density basis, allocation, or both. Only the specified samples are queried."""
from coupled_fit import *
from guard_proposal import apply as augment
from sample_joint import candidates
from hf_loo import select_h
from spectrum import expanded
from fd_measures import COMB
from wind_width import whiten
SCORE=['Single','Dual','Tied','Nested']
@lru_cache(None)
def vf(setting,fam):
 if fam==8:return model(4096,0,False)[0]
 return keys(setting)[fam]
@lru_cache(None)
def weights(setting,fam):
 with np.load(CAL/f'fit_{setting}_{fam}_20.npz') as t:
  assert int(t['setting'])==setting and int(t['family'])==fam
  return t['coef']
def one_matrix(z,w,v):
 return whiten(z,w,v['hit'])
def spatial_basis(base,setting,fam):
 X,T,B=base
 W=np.concatenate([np.ones((len(X),12,1)),B],2)
 if setting==2:W=np.concatenate([W,(B*B-1.)/2.**.5],2)
 law=vf(setting,fam)
 arg=expanded(np.array(law['P']),fam)
 w=np.exp(arg[None,:,:,0]);q=(T[:,:,None]-arg[None,:,:,1])/w
 g=(X[:,:,None]/w)*np.exp(-.5*q*q)
 raw=g[:,:,:,None]*W[:,:,None,:]
 raw[:,:,:,0]-=1.
 if fam==4:
  V=(g*q)[:,:,:,None]*W[:,:,None,:]
  raw=np.concatenate([raw,V],2)
 return raw.reshape(len(X),-1)
def betas(z,w,v,laws):
 T=one_matrix(z,w,v)
 ret={}
 for s,f in laws:
  if f==8:B=features(model(4096,0,False)[0],z,w,v)
  else:B=spatial_basis(T,s,f)
  coef=weights(s,f)
  # Each reported budget uses its own pre-fitted coefficients. All work over environmental
  # coordinates is done before the nonlinear queries.
  ret[s,f]=((B@coef[:,3:].transpose(1,0,2).reshape(B.shape[1],-1)).reshape(len(z),6,3)*nom,coef[:,:3])
 return ret
def posterior7(z,w,v,F,m,s,read,h=32,refine=True):
 a=F[:,:,0];ml=np.log(a);sl=scales(z)
 ok=(z[:,0]>=0)&(z[:,0]<=8)&(abs(z[:,3])<=6)&(abs(z[:,4])<=5)
 valid=(abs(m-ml)<np.maximum(5*sl,.012))&ok[:,None]
 # The activated channel has to agree with the storey controlling the LF + NN record.
 upper_active=s[:,0]==.00065
 matches_up=np.isin(F[:,0,1],[28,29])&upper_active
 matches_low=(F[:,0,1]==4)&(~upper_active)
 valid[:,0]&=matches_up|matches_low
 mt=np.where(valid,m,ml);st=np.where(valid,s,sl)
 norm=np.linalg.norm(w/nom,axis=1)
 pre=guardHF(z,h)
 p=union(mt,st);q=union(ml,sl)
 r=norm*np.sqrt(np.maximum(0,p*(1.-p)+.03*(p-q)**2));r[pre]=-1.
 add=np.argsort(-r,kind='stable')[:max(0,min(6,h-1)-len(pre))]
 idx=np.r_[pre,add].astype(int)
 obs=np.log(np.array([read(int(i))for i in idx])).reshape(-1,2)
 mu,sd=glm(mt,st,add,obs[len(pre):],nu=14. if refine else 8.)
 return dict(mean=mu,scale=sd,pilot=idx,tail=~valid,obs=obs,z=z,v=v,norm=norm,n=len(w))
def device(z,w,v,U,n,h,C,B,u,lf,hf,H='Normal',details=False):
 idx=COMB.index((n,h))
 d=screening(z,w,v,U,n)
 fit,slopes=betas(z,w,v,[B])[B]
 b=slopes[idx]
 D0=((w*d['S'][:,None]-fit[:,idx]-projection(w,d['j'],b))).mean(0)
 r=candidate(z,w,v,n,h,d,C)
 I=stages(r,u[0]);W=w[I]*(n/M)/r[I,None]
 L,F=lf(I)
 used=[]
 def read(i):
  j=int(I[i])
  if j in used or len(used)>=h:raise RuntimeError('invalid query')
  used.append(j)
  return hf(j)
 st=posterior7(z[I],W,subset(v,I),F,d['m'][I],d['s'][I],read,h)
 pilot=st['pilot']
 c,pi=next(select_h(st,h,[HNAMES.index(H)]))
 ids=stages(pi,u[1])
 rest=np.setdiff1d(ids,pilot)
 I1=np.r_[pilot,rest]
 y=np.r_[st['obs'].max(1)>=0.,np.array([read(i)for i in rest]).reshape(-1,2).max(1)>=1.]
 assert np.array_equal(I[I1],used)and len(used)==h
 G=(W*(c-d['S'][I])[:,None]-projection(W,L-d['j'][I],b)).mean(0)
 J=W[I1].T@((y-c[I1])/pi[I1])/n
 if details:return D0+G+J,dict(init=D0,LFNN=G,HF=J,I=I,hf=I[I1],pi=pi[I1],rho=r[I[I1]],Y=y,c=c[I1])
 return D0+G+J
def simulate(n,h,arm,B,seed):
 tm=time.perf_counter()
 z,w,meta=candidates(M,[101934,8174,seed],'joint')
 z,w,v,U,changed,rate=augment(z,~(meta['original']|meta['ref']),[16399478,seed],.5)
 ts=time.perf_counter()
 engine=Plane();net=FineNet(100)
 def lf(I):return slices(z[I],2).mean(1),np.asarray([signals(*net.both(u))for u in z[I]])
 def hf(i):return peaks(engine.simulate(z[i]))
 u=np.random.default_rng([13846,seed,n,h]).random(2)
 p,d=device(z,w,v,U,n,h,arm,B,u,lf,hf,details=True)
 print('estimate',p,arm,B,'counts',len(z),len(d['I']),len(d['hf']),'seconds',ts-tm,time.perf_counter()-ts)
