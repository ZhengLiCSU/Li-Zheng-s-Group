"""Paired conditional and direct replay for the locked Duffing protocols. No training or tuning."""
from osc_fair_test import *
import hashlib
GROUPS=1024
LOCK=ROOT/'final2'
NAMES=['adaptive_single','adaptive_dual','two_centres_equal_width','two_widths_common_centre']
SEEDS=34188301
DRAWS=64
def materialize():
 a=levels2(2,1)
 assert all((z['family']==k and z['mode']==2)for k,r in enumerate(a)for z in r.ravel())
 for r in a[1].ravel():assert np.exp(r['a'][6])>=1.5-1.e-8
 for r in a[2].ravel():assert r['a'][6]==0.
 for r in a[3].ravel():assert r['a'][1]==r['a'][7]
 return a
