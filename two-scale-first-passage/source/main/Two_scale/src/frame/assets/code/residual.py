"""Signed response residual. Trained on 112 newly integrated planar-frame histories only."""
from lf import *
import json,sys
def increment(y):
 return np.diff(y,axis=0,prepend=0.).T/.0072
def features(u,z):
 x=increment(u)
 # Signed interstorey history along height. Use short lags to correct temporal discretization.
 x0=x[:,1::4]
 v=np.empty_like(x0);v[0]=0.;v[1:]=x0[1:]-x0[:-1]
 a=np.empty_like(v);a[0]=0.;a[1:]=v[1:]-v[:-1]
 T=np.empty((401,4));T[:]=z[[0,1,3,4]]
 return x,np.column_stack([x0,v,a,T])
class Net:
 def both(self,z):
  u=self.lf.simulate(z)
  x,H=features(u,z);p=self.w;H=H.astype(np.float32)
  y=H@p['linear']+p['intercept']+np.tanh(H@p['hidden']+p['bias'])@p['readout']
  y[0]=0.
  return u,u+.0072*y.T.cumsum(axis=0)
 def simulate(self,z):return self.both(z)[1]
 def margin(self,z):
  return np.repeat(np.array([np.log(peaks(self.simulate(row)).max()) for row in z])[:,None],3,axis=1)
def train(X,Y,path):
    import torch
    torch.manual_seed(62012691)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    center=X.mean(0);scale=X.std(0)
    offset=Y.mean(0);ys=Y.std(0)
    Z=(X-center)/scale;T=(Y-offset)/ys
    # Skip component fits the signed increments. The nonlinear branch models the remainder.
    Q=np.column_stack([Z,np.ones(len(Z))])
    R=np.linalg.solve(Q.T@Q+0.01*np.eye(Q.shape[1]),Q.T@T)
    x=torch.tensor(Z,dtype=torch.float32)
    y=torch.tensor(T-Q@R,dtype=torch.float32)
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],32),torch.nn.Tanh(),torch.nn.Linear(32,45))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=.0002)
    for epoch in range(80):
        for idx in torch.randperm(x.shape[0]).split(1024):
            pred=model(x[idx])
            loss=(pred-y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward();opt.step()
        sched.step()
        if (epoch+1)%30==0:print('epoch',epoch+1,'minibatch normalized MSE',loss.item(),flush=True)
    with torch.no_grad():
        W1=model[0].weight.numpy().T.astype(float)/scale[:,None]
        b1=model[0].bias.numpy().astype(float)-center@W1
        W2=model[2].weight.numpy().T.astype(float)*ys
        b2=model[2].bias.numpy().astype(float)*ys
    linear=R[:-1]*ys/scale[:,None];intercept=R[-1]*ys+offset+b2-center@linear
    fit=X@linear+intercept+np.tanh(X@W1+b1)@W2
    rel=float(np.linalg.norm(fit-Y)/np.linalg.norm(Y))
    np.savez(path,linear=linear,intercept=intercept,hidden=W1,bias=b1,readout=W2)
    return rel
