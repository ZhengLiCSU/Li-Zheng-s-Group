"""Independent evaluation of conditional scale widths on a common input-bank extension.
Only the offline diagnostic identities use labels outside N,H. See system_deploy.device."""
from system_deploy import *
from w6_evaluate import phases,moments,sha256
from guard_bank import read_alt,AUX
from concurrent.futures import as_completed,ProcessPoolExecutor
from pathlib import Path
ARMS=[
 ('One','Single',2,0),('Two','Dual',2,2),('Tied','Tied',2,1),('Derivative','Single',2,4),
 ('Centered','Single',2,3),('ScaleOnly','Single',2,2),('AllocationOnly','Dual',2,0),
 ('TiedScale','Single',2,1),('Nested','Nested',2,2),('Energy','Energy',2,2),
 ('Base1','Single',2,8),('Base2','Dual',2,8),('Linear1','Single',1,0),
 ('Linear2','Dual',1,2),('LinearTied','Tied',1,1),('LinearDer','Single',1,4),
 ('LinearCtr','Single',1,3)]
COLS=list(dict.fromkeys(a[1] for a in ARMS))
CONTROL=list(dict.fromkeys((a[2],a[3])for a in ARMS))
OUT=S7/'out'

def score(g,U,stage_data,j,n,h,nphase,verbose=False):
 z,w,v,L,F,y=g
 ix=COMB.index((n,h))
 R0,Y=stage_data
 d=screening(z,w,v,U,n)
 u=phases(j,n,nphase)[:,[0,1+hs.index(h)]]
 X=np.c_[w*(Y-d['S'])[:,None],(w/nom)*(L-d['j'])[:,None]]/M
 control={}
 for b in CONTROL:
  B,sl=R0[b];sl=sl[ix]
  prior=w*Y[:,None]-B[:,ix]-projection(w,L,sl)
  full=prior.mean(0);ref=prior.var(0,ddof=1)/M
  a=np.vstack([np.eye(3),-sl*nom[None,:]])
  control[b]=(full,ref,a)
  if verbose:
   old=(w*d['S'][:,None]-B[:,ix]-projection(w,d['j'],sl)).mean(0)
   np.testing.assert_allclose(full,old+X.sum(0)@a,atol=1.e-14,rtol=1.e-12)
   if b[1]!=8:
    b00=center(z,w,v,L,U,*b)
    np.testing.assert_allclose((b00@weights(*b)[ix])*nom,B[:,ix]+projection(w,L,sl),atol=1.e-14,rtol=1.e-11)
 T=[];estim=[];receipts=[];diagnostics=[]
 accum={}
 for cm in COLS:
  r=candidate(z,w,v,n,h,d,cm)
  assert np.all((r>0.)&(r<=1.))and abs(r.sum()-n)<1.e-7
  ph=phaseplan(r,np.arange(M))
  _,dx,delta=moments(ph,X,r,True)
  assert np.max(abs(dx@delta))<1.e-11
  K=delta.T@(dx[:,None]*delta)
  cerror=[];herror=[];hv=[];pil=[]
  for k,(s,t)in enumerate(u):
   I=draw(ph,s);assert len(I)==n
   W=w[I]*(n/M)/r[I,None]
   st=posterior7(z[I],W,subset(v,I),F[I],d['m'][I],d['s'][I],lambda l:y[I[l]],h)
   pilot=st['pilot'];pil.append(len(pilot))
   c,pi=next(select_h(st,h,[0]))
   assert np.all(pi[pilot]==1.) and np.min(pi)>0. and abs(pi.sum()-h)<1.e-7
   E=W*((Y[I]-c)/n)[:,None];ph1=phaseplan(pi,np.arange(n))
   V=moments(ph1,E,pi)
   ii=draw(ph1,t)
   assert len(ii)==h
   he=(E[ii]/pi[ii,None]).sum(0)-E.sum(0)
   ce=(X[I]/r[I,None]).sum(0)-X.sum(0)
   cerror.append(ce);herror.append(he);hv.append(V)
   if not k:
    selected=np.r_[pilot,np.setdiff1d(ii,pilot)]
    assert len(np.unique(selected))==h
    tab=np.zeros((64,5));tab[:h]=np.stack([I[selected],r[I[selected]],pi[selected],c[selected],Y[I[selected]]],1)
    receipts.append(tab)
  diagnostics.append(np.array([r.min(),r.sum(),np.sum(r==1.),min(pil),max(pil),np.mean(pil)]))
  accum[cm]=(K,np.stack(cerror),np.stack(herror),np.mean(hv,axis=0))
 for name,cm,s,f in ARMS:
  full,V,a=control[s,f]
  K,ec,eh,vh=accum[cm]
  cv=np.maximum(np.diag(a.T@K@a),0.)
  answer=full+ec@a+eh
  if verbose and (n==2048 or name in ['One','Two','Tied','Derivative','Nested','Energy']):
   online,receipt=device(z,w,v,U,n,h,cm,(s,f),u[0],lambda I:(L[I],F[I]),lambda j:y[j],details=True)
   np.testing.assert_allclose(online,answer[0],rtol=1.e-11,atol=1.e-15)
   np.testing.assert_array_equal(receipt['hf'],receipts[COLS.index(cm)][:h,0].astype(int))
  T.append(np.stack([full,V,cv,vh]))
  estim.append(answer)
 return dict(totals=np.stack(T),observed=np.array(estim),query=np.stack(receipts),diag=np.stack(diagnostics))
