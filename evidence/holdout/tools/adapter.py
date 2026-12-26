"""Adapter between released v1 benchmark and a distinct, frozen build of the v2 solver."""
from pinned import ROOT,LOCK,sha
import json
manifest=LOCK/'solver.json'
assert sha(manifest.read_bytes())=='af44035c940571e9e7b127e0eda3b46a31062d083cbe1d4e9f37c72071595a62'
for key,known in json.loads(manifest.read_text()).items():
    source=ROOT/'isolated'/'rayguard'/key
    assert sha(source.read_bytes())==known,key
from isolated.rayguard.preserve import constrain,correct
from isolated.rayguard.guard import _k as v2kernel
from rayguard.guard import _k as v1kernel
from rayguard.grid import unit
from evidence.methods import capped
from scipy.ndimage import gaussian_filter
assert v2kernel._handle!=v1kernel._handle, 'shared library collision'
def matched(p,n,v,depth):
    g=capped(n, unit(gaussian_filter(n,(10,10,0))))
    return constrain(p,n,v,depth,g,sweeps=0)
