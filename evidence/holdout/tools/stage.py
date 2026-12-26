"""Stage only the CT addresses from the locked geometry selector. No solver here."""
from pinned import *
import argparse
def load_selection(digest):
    p=LOCK/'selection.json'
    assert sha(p.read_bytes())==digest
    sel=json.loads(p.read_text())
    assert sel['source']==SOURCE_LOCK and sel['inputs']==getall()
    assert sel['script']==sha((ROOT/'tools'/'choose.py').read_bytes())
    keys=sel['chunks']
    assert len(set(keys))==len(keys)<=176
    for key in keys:
        row=next(row for row in rows if key.startswith(row['volume']))
        parts=key.removeprefix(row['volume']).split('/')
        assert len(parts)==3 and all(a.isdecimal() for a in parts)
    return sel
def stage(digest):
    sel=load_selection(digest)
    keys=sel['chunks']
    size=128**3
    todo=sum(not (CACHE/key).exists() for key in keys)
    if used()+size*todo>MAX:
        raise RuntimeError('Download limit exceeded')
    out={}
    for j,key in enumerate(keys,1):
        data=get(key,size,size=size)
        out[key]=sha(data)
        if j%10==0:
            print(j,'/',len(keys),'bytes accounted',used(),flush=True)
    target=LOCK/'objects.json'
    if target.exists():
        assert json.loads(target.read_text())==dict(selection=digest,ct=out)
    else:
        write(target,dict(selection=digest,ct=out))
    print(sha(target.read_bytes()),'bytes accounted',used(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('selection_digest')
    stage(ap.parse_args().selection_digest)
