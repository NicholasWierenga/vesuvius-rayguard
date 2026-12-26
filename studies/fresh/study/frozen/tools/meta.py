from fetch import *
import gzip
D=json.loads(gzip.decompress(get("metadata.min.json")))["samples"]
def info(item,sid):
    s=D['PHerc'+item]; seg=s['segments'][sid]
    for t in seg['data']:
        if t['type']!='tifxyz-transformed':
            continue
        vid=t['parameters']['target_volume']; v=s['volumes'][vid]
        if not (8<=v['properties']['pixel_size_um']<=10):
            continue
        path=next(q['origins'][0]['path']+'0/' for q in v['data'] if q['type']=='ome-zarr')
        if not path.endswith('keV-masked.zarr/0/'):
            continue
        mesh=t['origins'][0]['path']
        assert v['properties']['license']['name']=='CC BY-NC 4.0' and s['scans'][v['scan_id']]['creation']['metadata']['location']=='ESRF Grenoble' and v['scan_id']>='2025'
        sz={k.split('/')[-1]:v for k,v in listing(mesh)[1].items()}
        meta=json.loads(get(mesh+'meta.json'))
        return dict(mesh=mesh,volume=path,scan=v["scan_id"],scale=meta.get("scale"),objects=sz)
    raise ValueError(sid)
if __name__=='__main__':
    for item,ids in {'0139':['20260311000000','20260115000000','20260127000000'],'0500P2':['20250919184434','20250919184430'],'0343P':['20250902171202','20250904233748'],'0814':['20260226110425','20251001060526'],'1447':['20260928183143'],'0009B':['20250919123506']}.items():
        for sid in ids:
            print(item,sid,info(item,sid),flush=True)
