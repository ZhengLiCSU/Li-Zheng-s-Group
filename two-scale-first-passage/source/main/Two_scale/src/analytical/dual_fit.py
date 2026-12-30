"""Two spatial resolutions in signed probability corrections. Fit all models on one common calibration budget."""
from section_online import *
BAND=np.load(TGT/'control.npz')
RADIUS=BAND['grid'];V=BAND['C'];MEAN=BAND['T']
def orthogonal(F,Y,orient=True,g=RADIUS,norm=2.,factor=1.5):
 # F: samples × instruments. Both fitted coefficients act on the conditional masses, never on inverse sampling probabilities.
 F=F.copy()
 if orient:F-=F.mean(0);Y=Y-Y.mean()
 G=(F.T@F)/len(F)
 C=F.T@Y/len(F)
 scalar=(C/np.maximum(np.diag(G),1e-30)).clip(-norm,norm)
 v=Y@Y/len(Y)
 S=v+scalar**2*G.diagonal()-2*scalar*C
 i,j=np.triu_indices(F.shape[1],1)
 # The two radii must apply to identical polynomial, aspect ratio and radius adaptation.
 flag=(g[i,1]==g[j,1])&(g[i,2]==g[j,2])&(g[i,3]==g[j,3])&(g[j,0]>=g[i,0]*factor)
 D=G[i,i]*G[j,j]-G[i,j]**2
 a=(C[i]*G[j,j]-C[j]*G[i,j])/np.maximum(D,1e-80)
 b=(C[j]*G[i,i]-C[i]*G[i,j])/np.maximum(D,1e-80)
 E=v-C[i]*a-C[j]*b
 ok=flag&(np.maximum(abs(a),abs(b))<norm)&(D>1.e-5*G[i,i]*G[j,j])&(E>0.)
 r=np.argmin(S);s=np.argmin(np.where(ok,E,np.inf))
 assert np.isfinite(S[r]) and ok[s]
 assert G[r,r]>0.
 return dict(single=np.array([r,scalar[r],r,0.]),two=np.array([i[s],a[s],j[s],b[s]]),
    mse=[v,S[r],E[s]],all_single=scalar,risk=S,idx=(i[ok],j[ok]),coef=np.c_[a[ok],b[ok]],energy=E[ok])
def matrix(x,k):
 a=((x-X[0])/DX).clip(0,len(X)-1)
 ix=np.minimum(a.astype(int),len(X)-2);t=a-ix
 return V[:,:,k][:,ix]*(1.-t)+V[:,:,k][:,ix+1]*t
def slopes(g,k,m,phase,mode,seed,hh=(32,64),grid=RADIUS):
 # The only HF labels read at calibration are from these independent profiles.
 u=(np.arange(m)+phase)/m
 x,w=g.transform(u);a,s,b=g.evaluate(x,k);v=refine(x,a,s,b,k,peak)
 Z=w[:,None]*(half(matrix(x,k))-half(a)).T
 Y=w*diff(v,a)
 if mode=='direct':return orthogonal(Z,Y)
 hm=np.arange(m)
 groups=[];err=[]
 for h in hh:
  q=quotas(h)[k]-1
  u=rr(seed,m,h,k,3).random((384,1))
  if mode=='boundary':
   # Predict the error of stratified sample means by interpolation of the calibration field.
   tx=(u+np.arange(q))/q*m-phase
   ii=np.floor(tx).astype(int);a=tx-ii
   idx=ii%m;ip=(ii+1)%m
   pred0=np.mean((1.-a)*Y[idx]+a*Y[ip],1)
   F=(Z[idx]*(1.-a)[:,:,None]+Z[ip]*a[:,:,None]).mean(1)
  else:raise KeyError(mode)
  groups.append(F-F.mean(0));err.append(pred0-pred0.mean())
 return orthogonal(np.vstack(groups),np.concatenate(err),g=grid)
