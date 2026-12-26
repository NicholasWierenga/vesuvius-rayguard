"""Offline, secondary analysis of whole-depth work items on the original or second test panel."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from evidence.ablate import reject
from evidence.ct_validation import evaluate
from evidence.methods import arms
from rayguard.blocks import crowded, export
from rayguard.endpoint import rounded_endpoint_flags
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.profiles import endpoint_pixels, extract
from rayguard.render import render
from rayguard.sample import quantize, sample

PINS = {
    'sources':'2f0282ef40d69e5067da71d368db2485ed39fe141fc6949f95ebd795ca07a573',
    'selection':'20dba4a2fba87f77c8c0a459e2589e4b0adea8daaa398d620c2971eaf61513b9',
    'objects':'e1caa8f3ced5131e5ec9c55ca3a1dc1a0ce2d141b208ca87ee105d5b5c3eac6c'
}
OFFSETS = np.arange(28, dtype='f') - 13.5


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Input differs from the frozen study: {path}')
    return data


def volume(cache, row, patch, hashes):
    start, end = np.array(patch['start']), np.array(patch['end'])
    vol = np.empty(end-start, np.uint8)
    count = 0
    for chunk in patch['chunks']:
        key = row['volume'] + '/'.join(map(str, chunk))
        raw = checked(cache/key, hashes[key])
        tile = np.frombuffer(raw, np.uint8).reshape(128,128,128)
        base = np.asarray(chunk)*128
        lo, hi = np.maximum(base,start), np.minimum(base+128,end)
        vol[tuple(map(slice,lo-start,hi-start))] = tile[tuple(map(slice,lo-base,hi-base))]
        count += int(np.prod(hi-lo))
    if count != vol.size:
        raise ValueError('Incomplete CT footprint')
    return vol, start


def measure(grid, source, label, patch, ct, origin, tmp, original=False):
    box = patch['box']
    methods, allowed = {}, {}
    solvers = ('guard',) if original else ('guard','preserve')
    for name in ('bicubic',*solvers,'linear'):
        dest = tmp/name
        report = render(grid,ct,box,dest,origin=origin,mode=name,source=source)
        if report['supported_samples'] != 28*80*80:
            raise ValueError('Missing samples')
        data = np.stack([tifffile.imread(p) for p in sorted((dest/'layers').glob('*.tif'))])
        allowed[name] = (tifffile.imread(dest/'status.tif') == 3).all(axis=0)
        with np.load(dest/'geometry.npz') as g:
            methods[name] = g['xyz']-origin[::-1], g['direction'], data
    fields = arms(grid,box)
    p,n = fields['bicubic']
    v = np.ones((80,80),bool)
    before = check(p,n,v,13.5)[0]
    smooth = fields['gauss10'][1]
    alternatives = {
        'gauss10': smooth,
        'gauss10_sim': reject(p,n,smooth,before,v,simultaneous=True)
    }
    if not original:
        from rayguard.preserve import constrain
        alternatives['gauss10_keep'] = constrain(p,n,v,13.5,smooth,sweeps=0)[0]
    for name,d in alternatives.items():
        raw,inside = sample(ct,origin,p,d,OFFSETS)
        limits = check(p,d,v,13.5,True)[1]
        allowed[name] = inside.all(axis=0) & (limits.min(-1)>13.5)
        methods[name] = p-origin[::-1],d,quantize(raw,ct.dtype)
    voxels = ct.astype('d')
    spaced = {}
    full = np.full((28,80,80),3,np.uint8)
    for name,(q,d,_) in methods.items():
        global_xyz = (q+origin[::-1]).astype('f')
        flags = rounded_endpoint_flags(global_xyz,d,OFFSETS,v)
        spaced[name] = allowed[name] & ~crowded(global_xyz,d,OFFSETS,full,.25) & ~endpoint_pixels(flags[0]|flags[1])
        if name in ('bicubic','guard','preserve','linear'):
            pack = tmp/(name+'.npz')
            extract(tmp/name,pack)
            with np.load(pack,allow_pickle=False) as features:
                np.testing.assert_array_equal(features['rejection_bits']==0,spaced[name])
    for size in (16,32):
        routes = {}
        for mode in solvers:
            directory = tmp/(mode+str(size))
            manifest = export(tmp/'bicubic',tmp/mode,directory,side=size,margin=8,status_only=True)
            routes[mode] = {(a['x'],a['y']):a['route'] for a in manifest['blocks']}
            for item in manifest['blocks']:
                if item['route']=='defer':
                    continue
                source_mode = 'bicubic' if item['route']=='native' else mode
                x,y = item['x']-box[0],item['y']-box[1]
                np.testing.assert_array_equal(tifffile.imread(directory/item['file']),
                    methods[source_mode][2][:,y:y+size,x:x+size])
            filtered = export(tmp/'bicubic',tmp/mode,tmp/(mode+str(size)+'-spaced'),
                              side=size,margin=8,min_spacing=.25)
            for item in filtered['blocks']:
                x,y = item['x']-box[0],item['y']-box[1]
                a = np.s_[y:y+size,x:x+size]
                action = 'native' if spaced['bicubic'][a].all() else 'extra' if spaced[mode][a].all() else 'defer'
                if item['route'] != action:
                    raise ValueError('Spacing filter selection mismatch')
        for i in range(8,72,size):
            for j in range(8,72,size):
                sl = np.s_[i:i+size,j:j+size]
                x,y = box[0]+j,box[1]+i
                good = {k:bool(a[sl].all()) for k,a in allowed.items()}
                for k in routes:
                    route = 'native' if good['bicubic'] else 'extra' if good[k] else 'defer'
                    if routes[k][x,y] != route:
                        raise ValueError('Work item selection mismatch')
                if size==16:
                    core = np.zeros((16,16),bool)
                    core[4:12,4:12] = True
                    inputs = {k:(p[sl],d[sl],a[(slice(None),)+sl]) for k,(p,d,a) in methods.items()}
                    scores = evaluate(voxels,inputs['bicubic'][0],OFFSETS,inputs,core)['methods']
                for k,flag in good.items():
                    row = dict(mesh=source['id'],window=label,x=x,y=y,side=size,method=k,
                               passed=int(flag),native=int(good['bicubic']),
                               spaced=int(spaced[k][sl].all()),native_spaced=int(spaced['bicubic'][sl].all()),
                               targets='',mae='',paired_gain_pct='')
                    if size==16:
                        native = scores['bicubic']['all']['mae']
                        score = scores[k]['all']
                        row.update(targets=score['n'],mae=score['mae'],paired_gain_pct=100*(1-score['mae']/native))
                    yield row


def additional_cases(work):
    lock = {k:json.loads(checked(work/'lock'/(k+'.json'),h)) for k,h in PINS.items()}
    cache = work/'inputs'
    for key,h in lock['selection']['inputs'].items():
        checked(cache/key,h)
    for source in lock['sources']['selected']:
        mesh = cache/source['mesh']
        if (mesh/'mask.tif').exists():
            raise ValueError('Unexpected extra mesh mask')
        grid = Grid.read(mesh)
        choices = lock['selection']['selections'][source['id']]['kept']
        for label,patch in choices.items():
            ct,origin = volume(cache,source,patch,lock['objects']['ct'])
            yield grid,source,label,patch,ct,origin


def original_cases(cache):
    from evidence import crops, data
    old = data.fetch
    def offline(cache,key,limit=16_000_000):
        if key not in data.PINS or not (cache/key).is_file():
            raise FileNotFoundError(key)
        return old(cache,key,limit)
    data.fetch = crops.fetch = offline
    plan = json.loads((Path(__file__).parent/'patches.json').read_text())
    for name,source in data.SOURCES.items():
        if source['split']!='test':
            continue
        grid = Grid.read(data.mesh(cache,name))
        for index,patch in enumerate(plan[name]['patches']):
            label='control' if patch['group']=='control' else str(index)
            ct,origin=crops.crop(cache,name,grid,patch['box'])
            yield grid,dict(source,id=name),label,patch,ct,origin


def run(work, output, original):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    records = []
    cases = original_cases(work) if original else additional_cases(work)
    for grid,source,label,patch,ct,origin in cases:
        with TemporaryDirectory(dir=output.parent) as td:
            records.extend(measure(grid,source,label,patch,ct,origin,Path(td),original))
        print(source['id'],label,'verified',flush=True)
    if len(records) != (16*20*5 if original else 25*20*7):
        raise ValueError('Incomplete panel')
    with output.open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    bends = [r for r in records if r['window']!='control']
    for side in (16,32):
        print(side,dict(Counter(r['method'] for r in bends if r['side']==side and r['passed'])))
        print(side,'endpoint and spacing >=0.25',dict(Counter(r['method'] for r in bends if r['side']==side and r['spaced'])))
    for mode in (('guard',) if original else ('guard','preserve')):
        for measure_key,baseline in [('passed','native'),('spaced','native_spaced')]:
            new = [r['paired_gain_pct'] for r in bends if r['side']==16 and r['method']==mode
                   and r[measure_key] and not r[baseline]]
            print(mode,measure_key,'new 16 x 16 blocks',len(new),'lower CT error',sum(g>0 for g in new),
                  'mean paired gain %',float(np.mean(new)),'worst %',min(new))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path,help='Original benchmark cache or complete second study replay directory')
    ap.add_argument('--original',action='store_true',help='Use the original 16 regions instead of the five-mesh test panel')
    ap.add_argument('output',type=Path,help='New CSV file, no CT arrays stored')
    args=ap.parse_args()
    run(args.work,args.output,args.original)
