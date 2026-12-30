"""Condition exactly on the direction of the harmonic coefficients.
Integrate out their radius as well as the independent forcing amplitude.
The axis is physical log-load, in units of the lognormal standard deviation."""
from osc_grid19 import *
from scipy.special import gammaln
from scipy.interpolate import CubicSpline
D20=X/'D20'
def polar(z):
 a=z.copy();a[:,2]=0.
 a[:,3:]*=4./np.linalg.norm(a[:,3:],axis=1)[:,None]
 return a
def integrate(z,lo=.17,hi=18.,K=80):
 # Gauss-Legendre quadrature on the chi density, for pilot checks only.
 x,w=np.polynomial.legendre.leggauss(K);r=x*((hi-lo)*.5)+(lo+hi)*.5
 w*=((hi-lo)*.5)*np.exp(-r*r*.5+15.*np.log(r)-7.*np.log(2.)-gammaln(8.))
 J=dist.ORDER[:-1];Y=z[:,J].copy()
 Y[:,2:]/=np.linalg.norm(Y[:,2:],axis=1)[:,None]
 p0=Y.copy();p0[:,2:]=0.;p1=Y-p0
 m,chi,v,sd,t=dist.params()
 tot=np.zeros(len(Y))
 for k in range(len(m)):
  c=p0-m[k,:-1];a=((p1@chi[k])*p1).sum(1)-1.
  b=((c@chi[k])*p1).sum(1)
  d=((c@chi[k])*c).sum(1)-(p0*p0).sum(1)
  tot+=np.exp(t[k]-.5*d)*(np.exp(-.5*a[:,None]*(r*r)-b[:,None]*r)@w)
 return tot
@lru_cache(None)
def chi_grid():
 # density of normalized log radius, transformed to the physical amplitude.
 g=np.arange(-10.,10.00001,.002)
 l=np.linspace(-12.,5.,341);r=4*np.exp(.45*l)
 w=.45*np.exp(16.*np.log(r)-.5*r*r-7*np.log(2.)-gammaln(8.))*(l[1]-l[0])
 assert abs(w.sum()-1.)<1.e-12
 a=g[:,None]-l
 P=ndtr(-a)@w
 f=np.exp(-.5*a*a)@w/np.sqrt(2.*np.pi)
 return CubicSpline(g,P),CubicSpline(g,f)
def probcut(x):
 return chi_grid()[0](x)
def density(x):
 return chi_grid()[1](x)
def polar_ctrl(z,grid,q,delta=mid):
 # Outside the two endpoints the approximate profile is zero at left and one at right.
 vals=[];l=z[:,:-1];r=z[:,1:];dx=np.diff(grid)
 for a,b in zip(np.log(th),delta):
  left=l+b>=a;right=r+b>=a
  i,k=np.where(left!=right)
  y=grid[k]+(a-b-l[i,k])*dx[k]/(r[i,k]-l[i,k])
  P=np.bincount(i,np.where(right[i,k],1.,-1.)*probcut(y),minlength=len(l))
  P+=(z[:,0]+b>=a)*probcut(grid[0])
  P+=(z[:,-1]+b<a)*probcut(grid[-1])
  vals.append(P/q)
 return np.column_stack(vals)/nom
