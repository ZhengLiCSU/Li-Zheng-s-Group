from lf import *
def kernel(model,s,d,WEIGHTS,dt=.10):
 z=np.zeros(38);z[3]=s;z[4]=d
 m=np.exp(.08*s);e=np.exp(.10*s)
 u,G=model.gravity(z);G*=e;K=e*model.k+G;M=model.m+model.mf*m
 a,beta=rayleigh(z);C=a*M+beta*K
 g=.505;b=.25250625
 L=factor(M+g*dt*C+b*dt**2*K)
 P=2*M+(2*g-1)*dt*C-(.5+g-2*b)*dt**2*K
 Q=-M+(1-g)*dt*C-(.5-g+b)*dt**2*K
 T=round(20/dt)
 y=[]
 for i in range(len(WEIGHTS)):
  load=np.zeros((45,T+1));load[:,1]=WEIGHTS[i]*1.e6
  J=advance(L,P,Q,G,*model.arr,e,u,np.zeros(540),load,dt,1.e-10,g,b,True)[0]
  y.append((J[:,1:]-J[:,0,None])/1.e6)
 return np.stack(y),u[::12]
