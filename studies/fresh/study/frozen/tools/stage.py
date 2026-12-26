"""Only load and pin exact geometry-selected, uncompressed public chunks."""
from pins import *

SELECTION_SHA='2d2c4753930f42059323b0024662647e8b286756472ab0bfceb6dbbfeafb53ad'
def selected():
    p=LOCK/'selection.json'
    assert sha(p.read_bytes())==SELECTION_SHA
    s=json.loads(p.read_text())
    assert s['registration']==R_SHA and s['script']==sha((ROOT/'tools/select_random.py').read_bytes())
    assert 3<=sum(bool(q['chosen']) for q in s['meshes'])<=4
    references=set()
    prior=set(COHORT['previous_chunks'])
    for item,row in zip(s['meshes'],ROWS):
        assert item['alias']==row['alias'] and item['inputs']==get_mesh(row)
        for q in item['chosen'].values():
            for k in q['keys']:
                assert k.startswith(row['volume']) and k not in references and k not in prior
                parts=k[len(row['volume']):].split('/')
                assert len(parts)==3 and all(p.isdecimal() for p in parts)
                references.add(k)
    assert sorted(references)==s['ct_keys'] and len(references)<=192
    return s
def main():
    s=selected()
    chunk=128**3
    future=used()+sum(chunk for k in s['ct_keys'] if not (CACHE/k).is_file())
    if future>MAX:
        raise RuntimeError('Budget exceeded')
    objects={}
    sparse=[]
    path=LOCK/'objects.json'
    recorded=json.loads(path.read_text()).get("sparse",[]) if path.exists() else []
    for i,key in enumerate(s['ct_keys'],1):
        absent=False
        if key in recorded and not (CACHE/key).is_file() and os.environ.get("BLIND_DOWNLOAD")!="1":
            absent=True
        else:
            try:
                objects[key]=sha(get(key,chunk,size=chunk))
            except requests.HTTPError as error:
                if error.response.status_code!=404:
                    raise
                absent=True
        if absent:
            prefix=key.rsplit('/',1)[0]+'/'
            _,keys=listing(prefix)
            if key in keys:
                raise IOError("HTTP status and S3 prefix disagree")
            row=next(r for r in ROWS if key.startswith(r['volume']))
            if row['zarray']['fill_value']!=0:
                raise ValueError("Unexpected sparse fill metadata")
            sparse.append(key)
            objects[key]=sha(bytes(chunk))
            print('Confirmed sparse chunk',i,flush=True)
        if i%12==0:
            print(i,'staged',used(),flush=True)
    doc=dict(selection=SELECTION_SHA,ct=objects,sparse=sparse)
    if path.exists(): assert json.loads(path.read_text())==doc
    else: write(path,doc)
    print('digest',sha(path.read_bytes()),'charged',used())
if __name__=='__main__': main()
