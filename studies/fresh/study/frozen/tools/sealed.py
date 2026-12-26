"""Sealed inputs. Absent sparse Zarr chunks never become CT measurements."""
import json
import itertools
import numpy as np
from stage import selected, LOCK, ROWS, CACHE, sha, SELECTION_SHA

OBJECT_SHA='d5ea2b7cc982ac2971dad0fdbce7c64cec722a55768f6c42207d654c2d28efba'
SPARSE_SHA='28a8b3b6d9b2defb575bcc061408ffc201acb6754e9984f706e2d6c5aa4494d9'

def cases():
    sel=selected()
    for name,digest in [('objects',OBJECT_SHA),('sparse',SPARSE_SHA)]:
        assert sha((LOCK/(name+'.json')).read_bytes())==digest
    catalog=json.loads((LOCK/'objects.json').read_text())
    sparse=json.loads((LOCK/'sparse.json').read_text())
    assert sparse['objects']==OBJECT_SHA and catalog['selection']==SELECTION_SHA
    assert set(sel['ct_keys'])==set(catalog['ct'])
    for mesh,row in zip(sel['meshes'],ROWS):
        for label,window in mesh['chosen'].items():
            ident=row['alias']+'-'+label
            exclusion=ident in sparse['windows']
            assert exclusion==bool(set(window['keys']).intersection(catalog['sparse']))
            yield ident,row,label,window,None if exclusion else catalog['ct']

def extract(window,hashes):
    if hashes is None:
        return None,None
    lo,hi=np.asarray(window['origin']),np.asarray(window['end'])
    arr=np.empty(hi-lo,np.uint8)
    count=0
    for key in window['keys']:
        data=(CACHE/key).read_bytes()
        if sha(data)!=hashes[key]: raise IOError('Mismatched CT object')
        start=128*np.array(list(map(int,key.split('/')[-3:])))
        a,b=np.maximum(lo,start),np.minimum(hi,start+128)
        region=tuple(map(slice,a-lo,b-lo))
        src=tuple(map(slice,a-start,b-start))
        arr[region]=np.frombuffer(data,np.uint8).reshape((128,128,128))[src]
        count+=int(np.prod(b-a))
    if count!=arr.size: raise ValueError('Incomplete CT rectangle')
    return arr,lo
