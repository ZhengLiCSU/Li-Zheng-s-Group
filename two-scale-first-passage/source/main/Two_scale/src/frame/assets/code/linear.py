"""Fast linearized dynamic analysis using discrete impulse superposition.
Only the load shape is interpolated. All joint coordinates are retained.
"""
from plane import *
from wind import t as clock, basis, power, height
from scipy.interpolate import CubicSpline
from scipy.fft import rfft,irfft
from functools import lru_cache
@njit(cache=True)
def wind_knots(z,ts,amp,floors,power,height):
 v=np.zeros((len(floors),len(ts)-1))
 I=.18*min(max(.18*np.exp(.1*z[1]),.05),.45)
 L=min(max(.15*np.exp(.15*z[2]),.03),.45)
 phi=2*np.pi*(.5+.16*np.tanh(z[5]))
 for i,j in enumerate(floors):
  U=power[j]*np.exp(.12*z[0])
  coh=np.exp(-.12*(162-height[j])/max(U,1.))
  scale=.5*1.225*24*3.6*U**2
  a=I*coh*scale;b=I*(1.-coh)*scale;c=L*scale
  om=2*np.pi*.30*ts[1];om2=2*np.pi*.12/24*U*ts[1]
  cc=np.cos(om);ss=np.sin(om);cc2=np.cos(om2);ss2=np.sin(om2)
  sa=np.sin(phi+.03*j);ca=np.cos(phi+.03*j)
  sb=np.sin(phi+.015*j);cb=np.cos(phi+.015*j)
  for k in range(len(ts)-1):
   sa,ca=cc*sa+ss*ca,cc*ca-ss*sa
   sb,cb=cc2*sb+ss2*cb,cc2*cb-ss2*sb
   v[i,k]=a*amp[k+1]+b*sa+c*sb
 return v
@njit(cache=True)
def fill(out,bias,n):
 y=np.empty((45,401))
 for i in range(45):
  y[i,0]=bias[i]
  for k in range(400//n):y[i,(k+1)*n]=out[i,k]+bias[i]
  if n==2:
   y[i,1]=(5*y[i,0]+15*y[i,2]-5*y[i,4]+y[i,6])/16
   for k in range(3,398,2):
    y[i,k]=(9*(y[i,k-1]+y[i,k+1])-y[i,k-3]-y[i,k+3])/16
   y[i,399]=(5*y[i,400]+15*y[i,398]-5*y[i,396]+y[i,394])/16
 return y
