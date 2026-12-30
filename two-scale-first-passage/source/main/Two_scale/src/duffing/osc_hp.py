"""Independent final-stage selection comparison on the same inputs as study D2.
The trial uses only six pilot labels, then H-6 new labels in each evaluation arm.
The performance evaluator is kept separate and uses all known outcomes for scoring.
"""
from osc_kernel_compare import *
from osc_orbit import orbit
from concurrent.futures import as_completed
from osc_lock2 import LOCK as D2PATH
import hashlib
HFTRIAL=FOLDER/'final'
PHASES=16

def execute(state,h,arm,wt,u,read):
    J,obs,c,scores,mark,mask=state
    prob,scheme=selected(h,mask,scores[arm])
    remainder=np.setdiff1d(draw(scheme,u),J)
    ids=np.r_[J,remainder]
    assert len(ids)==h and len(set(ids))==h
    top=np.r_[obs,[read(int(i))for i in remainder]]
    v=wt[ids]/prob[ids]
    event=top[:,None]>=th
    est=(wt@c+v@(event-c[ids]))/len(wt)
    return est,ids,prob,scheme
