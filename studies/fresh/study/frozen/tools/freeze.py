from meta import *
import re
base=ROOT.parents[1]/'v2'/'candidate'
read=lambda rel:json.loads((base/rel).read_text())
previous=read('sources.json')
v2=read('evidence/holdout/lock/sources.json')
excluded=set('20261007213123 20261028201525 20251028222030 20260225160055 20260221022814 20260220213127 20261028110559'.split())
excluded.update(x['mesh'].split('/')[2][:14] for x in previous.values())
excluded.update(x['segment'] for x in v2['selected'])
old=set(read('evidence/objects.json'))|set(read('evidence/holdout/lock/objects.json')['ct'])|set(read('evidence/large/objects.json'))
old={k for k in old if re.search(r'/0/\d+/\d+/\d+$',k)}
choice=[('0139','20260127000000'),('1447','20260928183145'),('0814','20251001060526'),('0009B','20250919135433'),('0139','20260311000000')]
rows=[]
for ordinal,(sample,segment) in enumerate(choice):
    assert segment not in excluded
    record=info(sample,segment)
    zarr=json.loads(get(record['volume']+'.zarray'))
    assert zarr['chunks']==[128]*3 and zarr['zarr_format']==2 and zarr['dtype']=='|u1' and not zarr['compressor'] and zarr['order']=='C' and zarr['dimension_separator']=='/' and not zarr['filters']
    assert set(record['objects'])=={'x.tif','y.tif','z.tif','meta.json'}
    assert all(abs(scale-.05)<1e-7 for scale in record['scale'])
    record.update(alias=f'S{ordinal+1}',sample=sample,segment=segment,zarray=zarr)
    rows.append(record)
lock=ROOT/'lock'/'cohort.json'
assert not lock.exists()
pins={name:sha((base/'rayguard'/name).read_bytes()) for name in ['guard.py','grid.py','kernel.cpp','build.py','adaptive_refine.hpp','conserve.inc','polish.inc']}
write(lock,dict(protocol=sha((ROOT/'lock/protocol.md').read_bytes()),catalog=sha(get('metadata.min.json')),rows=rows,previous_segments=sorted(excluded),previous_chunks=sorted(old),selector_sources=pins))
print(sha(lock.read_bytes()),len(old),len(excluded),used())
