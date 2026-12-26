"""Offline replay of the original 16 ROIs on the corrected default build.

The continuous model and the one-sided Jacobian at actual rounded endpoints
are checked separately. Run from the root with python -m evidence.default_replay.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from evidence import data, crops
from evidence.benchmark import prepare, DEPTHS
from evidence.ct_validation import evaluate
from rayguard.endpoint import rounded_endpoint_flags
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.profiles import extract
from rayguard.render import render


def window(grid, cache, mesh, index, patch, reference, scratch):
    ct, ref, core, methods, report = prepare(cache,mesh,patch,grid)
    scores = evaluate(ct,ref,DEPTHS,methods,core)['methods']
    centers, normals, valid = grid.rays(patch['box'])
    origin = np.rint(centers[0,0]-ref[0,0]).astype(int)[::-1]
    if not np.array_equal(centers-origin[::-1],ref):
        raise ValueError('Origin does not match the reference points')
    target = scratch/'default'
    render(grid,ct,patch['box'],target,origin=origin,source=data.SOURCES[mesh])
    status = tifffile.imread(target/'status.tif')
    raw = np.stack([tifffile.imread(p) for p in sorted((target/'layers').glob('*.tif'))])
    np.testing.assert_array_equal(raw,methods['guard'][2])
    extract(target,scratch/'profiles.npz')
    with np.load(scratch/'profiles.npz') as packed:
        reject = packed['rejection_bits']
        packed_bits = packed['endpoint_bits']
    with np.load(target/'geometry.npz') as saved:
        np.testing.assert_array_equal(saved['xyz'],centers)
        np.testing.assert_array_equal(saved['original'],normals)
        np.testing.assert_array_equal(saved['direction'],methods['guard'][1])
    rows = []
    for name,(q,d,stack) in methods.items():
        r = reference[mesh,index,name]
        geo = report['geometry'][name]
        score = scores[name]['all']
        sites = (q+origin[::-1]).astype('f')
        bits = check(sites,d,valid,13.5)[0]
        ends = rounded_endpoint_flags(sites,d,DEPTHS,valid)
        numerical = (ends[0]|ends[1])!=0
        analytical = bits!=0
        if name=='bicubic':
            base_clear = ~numerical & ~analytical
        new_rounded = base_clear & ~analytical & numerical
        if name=='guard':
            np.testing.assert_array_equal(packed_bits,ends)
            if geo['new_triangle_sites'] or geo['center_max'] or geo['tilt_max']>10:
                raise ValueError('Default render violated an analytical constraint')
            for y,x in np.argwhere(new_rounded):
                # Every failed triangle has at least three vertices marked.
                if np.count_nonzero(reject[y:y+2,x:x+2] & 4) < 3:
                    raise RuntimeError('Rounded endpoint warning missing from profile pack')
                print(mesh,index,'rounded warning at canvas XY',x+patch['box'][0],y+patch['box'][1],
                      'local tip masks',status[[0,-1],y:y+2,x:x+2].tolist(),flush=True)
        row = dict(mesh=mesh,patch=index,group=patch['group'],method=name,
                   targets=score['n'],cells=geo['cells'],new_triangle_sites=geo['new_triangle_sites'],
                   max_tilt=geo['tilt_max'],center_max=geo['center_max'],
                   published_mae=float(r['mae']),observed_mae=score['mae'],
                   delta_mae=score['mae']-float(r['mae']),
                   observed_paired_gain_pct=100*(1-score['mae']/scores['bicubic']['all']['mae']),
                   rounded_nonpositive_on_clear=int((~analytical & numerical).sum()),
                   newly_rounded_on_clear=int(new_rounded.sum()),
                   decoded_stack_sha256=hashlib.sha256(stack.tobytes()).hexdigest())
        for k,v in [('n',row['targets']),('cells',row['cells']),('new_triangle_sites',row['new_triangle_sites'])]:
            if int(r[k])!=v:
                raise ValueError(f'Published {k} changed on {mesh}/{index}/{name}')
        if abs(row['delta_mae'])>1e-9:
            raise ValueError(f'Published reconstruction result changed on {mesh}/{index}/{name}')
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path,help='Existing complete original benchmark cache')
    ap.add_argument('out',type=Path,help='New CSV file')
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    # The source loader validates digests. Refuse to fetch anything missing.
    old = data.fetch
    def offline(cache,key,limit=16_000_000):
        if key not in data.PINS or not (cache/key).is_file():
            raise FileNotFoundError(key)
        return old(cache,key,limit)
    data.fetch = crops.fetch = offline
    here = Path(__file__).resolve().parent
    references = csv.DictReader((here/'results/patches.csv').read_text().splitlines())
    reference = {(r['mesh'],int(r['patch']),r['method']):r for r in references if r['split']=='test'}
    plan = json.loads((here/'patches.json').read_text())
    args.out.parent.mkdir(exist_ok=True,parents=True)
    rows=[]
    for key,source in data.SOURCES.items():
        if source['split']!='test':
            continue
        grid=Grid.read(data.mesh(args.cache,key))
        for j,patch in enumerate(plan[key]['patches']):
            with TemporaryDirectory(dir=args.out.parent) as tmp:
                rows.extend(window(grid,args.cache,key,j,patch,reference,Path(tmp)))
            print(key,j,'checked',flush=True)
    if len(rows)!=len(reference) or len(rows)!=96:
        raise ValueError('Incomplete replay')
    with args.out.open('x',encoding='utf-8',newline='') as f:
        writes=csv.DictWriter(f,fieldnames=list(rows[0]))
        writes.writeheader()
        writes.writerows(rows)
    bends=[r for r in rows if r['method']=='guard' and r['group']=='bend']
    print('Rows',len(rows),'maximum MAE change',max(abs(r['delta_mae']) for r in rows))
    print('Default geometry',sum(r['cells'] for r in bends),'affected cells,',
          sum(r['new_triangle_sites'] for r in bends),'new triangle sites')
    print('Additional rounded warnings on analytically clear cells',sum(r['newly_rounded_on_clear'] for r in bends))


if __name__ == '__main__':
    main()
