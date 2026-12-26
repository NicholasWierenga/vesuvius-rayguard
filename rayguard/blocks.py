"""Export separate whole-depth work items from a matched pair of RayGuard renders.

Prefer the original bicubic TIFFs. Require status 3 throughout the block.
By default also check endpoint orientation and adjacent sample spacing.
Never stitch independent blocks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from .endpoint import rounded_endpoint_flags
from .profiles import endpoint_pixels


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _open(root):
    info = json.loads((root / 'render.json').read_text(encoding='utf-8'))
    x, y, w, h = info['roi_xywh']
    offsets = np.array(info['offsets_along_geometric_normal_voxels'], dtype=np.float32)
    _require(offsets.ndim == 1 and len(offsets) >= 2 and np.isfinite(offsets).all(), 'Invalid offset list')
    _require(np.all(np.diff(offsets) > 0) or np.all(np.diff(offsets) < 0), 'Inconsistent layer order')
    status = tifffile.imread(root / 'status.tif')
    _require(status.shape == (len(offsets), h, w) and status.dtype == np.uint8,
             'Malformed layer status')
    _require(np.isin(status, (0, 1, 3)).all(), 'Unknown status code')
    _require(np.count_nonzero(status) == info['supported_samples'] and
             np.count_nonzero(status == 3) == info['locally_positive_samples'], 'Status totals differ from metadata')
    with np.load(root / 'geometry.npz', allow_pickle=False) as packed:
        _require(np.array_equal(offsets, packed['offsets']), 'Depth mismatch')
        geo = {k:packed[k] for k in ('xyz','direction','original','valid','limits')}
    _require(geo['valid'].shape == (h,w) and geo['valid'].dtype == bool, 'Invalid support shape')
    for name in ('xyz','direction','original','limits'):
        size = 2 if name == 'limits' else 3
        _require(geo[name].shape == (h,w,size) and np.isfinite(geo[name]).all(), f'Invalid {name}')
    valid = geo['valid']
    for name in ('direction','original'):
        _require(np.all(np.abs(np.linalg.norm(geo[name][valid],axis=-1) - 1) <= 2e-6),
                 f'Expected unit vectors for {name}')
    _require(np.all(np.linalg.norm((geo['direction'] - geo['original'])[valid],axis=-1)
                    <= 2*np.sin(np.deg2rad(5))), 'Correction exceeds ten degrees')
    _require(info['new_triangle_sites'] == 0, 'New warning triangle reported')
    names = sorted((root/'layers').glob('*.tif'))
    width = max(2,len(str(len(offsets)-1)))
    _require([p.name for p in names] == [f'{k:0{width}d}.tif' for k in range(len(offsets))],
             'Missing, duplicated or out-of-order layer')
    _require(info['dtype'] in ('uint8','uint16'), 'Invalid CT type')
    stack = np.empty(status.shape,dtype=info['dtype'])
    for k, t in enumerate(offsets):
        positive = geo['limits'][...,int(t>=0)] > abs(float(t))
        supported = status[k] != 0
        _require(np.all(~supported | geo['valid']) and np.array_equal(status[k] == 3, supported & positive),
                 'Status conflicts with geometry')
        layer = tifffile.imread(names[k])
        _require(layer.dtype == stack.dtype and layer.shape == (h,w), 'Inconsistent layer dimensions or type')
        stack[k] = layer
    return info, geo, status, stack


def _hash(stack):
    return hashlib.sha256(np.ascontiguousarray(stack)).hexdigest()


def crowded(xyz, direction, offsets, status, minimum):
    """Mark both rays of any in-bounds horizontal or vertical pair closer than the threshold."""
    _require(np.isfinite(minimum) and minimum >= 0, 'Invalid minimum spacing')
    mask = np.zeros(xyz.shape[:2], bool)
    if not minimum:
        return mask
    # Recreate the rounded global positions used by the float32 sampler.
    # Include neighbors outside the chosen block but inside the full render.
    for offset, layer in zip(offsets, status, strict=True):
        sites = (xyz + np.float32(offset)*direction).astype(np.float64)
        for axis in (0, 1):
            delta = np.diff(sites, axis=axis)
            near = np.linalg.norm(delta, axis=-1) < minimum
            inside = np.moveaxis(layer != 0, axis, 0)
            reject = np.moveaxis(near, axis, 0) & inside[1:] & inside[:-1]
            target = np.moveaxis(mask, axis, 0)
            target[1:] |= reject
            target[:-1] |= reject
    return mask


def endpoint_warning(geo, offsets):
    bits = rounded_endpoint_flags(geo['xyz'],geo['direction'],offsets,geo['valid'])
    return endpoint_pixels(bits[0] | bits[1])


def export(bicubic, corrected, output, *, side=16, margin=8, min_spacing=.25, status_only=False):
    """Export centered, nonoverlapping, full-depth blocks from a registered render pair."""
    native, guarded, output = map(Path, (bicubic,corrected,output))
    if output.exists():
        raise FileExistsError(output)
    _require(isinstance(side,int) and side>0 and isinstance(margin,int) and margin>=0, 'Invalid grid settings')
    b, gb, sb, vb = _open(native)
    g, gg, sg, vg = _open(guarded)
    _require(b['mode']=='bicubic' and g['mode'] in ('guard','preserve'), 'Expected bicubic and fixed-center corrected renders')
    _require(b.get('source') and b['source']==g.get('source'), 'Missing or different source identifiers')
    for key in ('roi_xywh','canvas_wh','offsets_along_geometric_normal_voxels','dtype'):
        _require(b[key]==g[key], f'Mismatch in {key}')
    for key in ('volume_origin_zyx','volume_shape_zyx'):
        _require(b.get(key)==g.get(key), f'Mismatch in {key}')
    signatures = (b.get('center_samples_sha256'),g.get('center_samples_sha256'))
    if all(signatures):
        _require(signatures[0]==signatures[1], 'Different CT values at matched sampling centers')
    for key in ('xyz','original','valid'):
        _require(np.array_equal(gb[key],gg[key]), f'Nonmatching geometry in {key}')
    _require(np.array_equal(gb['direction'],gb['original']), 'Baseline directions are not native')
    constant = np.all(gb['direction'] == gg['direction'],axis=-1)
    for t, bv, gv, bc, gc in zip(b['offsets_along_geometric_normal_voxels'],vb,vg,sb,sg):
        same = gb['valid'] if t==0 else constant
        _require(np.all(~same | ((bv==gv) & ((bc!=0)==(gc!=0)))), 'Intensity or support mismatch on unchanged rays')
    x0, y0, w, h = b['roi_xywh']
    cols, rows = (w-2*margin)//side, (h-2*margin)//side
    _require(min(cols,rows)>0, 'No complete blocks inside requested margin')
    xstart, ystart = (w-cols*side)//2, (h-rows*side)//2
    offsets = b['offsets_along_geometric_normal_voxels']
    if status_only:
        min_spacing = 0.
    tb = crowded(gb['xyz'],gb['direction'],offsets,sb,min_spacing)
    tg = crowded(gg['xyz'],gg['direction'],offsets,sg,min_spacing)
    eb = np.zeros_like(tb) if status_only else endpoint_warning(gb,offsets)
    eg = np.zeros_like(tg) if status_only else endpoint_warning(gg,offsets)
    manifest = {
        'format': 'independent-ct-blocks-1', 'source':b['source'], 'parent_roi_xywh':b['roi_xywh'],
        'canvas_wh': b['canvas_wh'], 'dtype':b['dtype'], 'offsets':b['offsets_along_geometric_normal_voxels'],
        'block_side':side, 'minimum_margin':margin, 'grid_origin_xy':[x0+xstart, y0+ystart],
        'checked_center_samples':bool(all(signatures)),
        'corrected_rounded_gate':g.get('rounded_gate'),
        'source_sha256_of_decoded_layers_zyx':{'bicubic':_hash(vb),'corrected':_hash(vg)},
        'min_spacing_voxels':float(min_spacing), 'corrected_mode':g['mode'],
        'volume_shape_zyx':b.get('volume_shape_zyx'), 'volume_origin_zyx':b.get('volume_origin_zyx'),
        'checked_endpoints':not status_only,
        'policy':'Require status 3 and selected checks. Prefer native, then corrected, else defer.',
        'usage':'Each work item is independent. Never stitch blocks. Local orientation does not ensure sheet identity.',
        'blocks':[]}
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix='.blocks-') as scratch:
        stage = Path(scratch)/'export'
        stage.mkdir()
        for i in range(rows):
            for j in range(cols):
                x, y = xstart+j*side, ystart+i*side
                cut = np.s_[y:y+side,x:x+side]
                full = (slice(None),)+cut
                nb, ng = (int(np.count_nonzero(s[full]!=3)) for s in (sb,sg))
                cb, cg = int(tb[cut].sum()), int(tg[cut].sum())
                rb, rg = int(eb[cut].sum()), int(eg[cut].sum())
                key = 'native' if nb==cb==rb==0 else 'extra' if ng==cg==rg==0 else 'defer'
                record = dict(x=x0+x,y=y0+y,route=key,native_warnings=nb,corrected_warnings=ng,
                              native_crowded_rays=cb,corrected_crowded_rays=cg,
                              native_endpoint_rays=rb,corrected_endpoint_rays=rg)
                manifest['blocks'].append(record)
                if key=='defer':
                    continue
                layer, geo = (vb,gb) if key=='native' else (vg,gg)
                data = layer[full]
                base = stage/key/f'x{x0+x}_y{y0+y}'
                base.parent.mkdir(exist_ok=True)
                tifffile.imwrite(base.with_suffix('.tif'),data,photometric='minisblack',metadata={'axes':'ZYX'})
                np.savez_compressed(base.with_suffix('.npz'), xyz=geo['xyz'][cut],
                    direction=geo['direction'][cut], original=gb['original'][cut], limits=geo['limits'][cut],
                    offsets=np.asarray(manifest['offsets'],dtype=np.float32), native_status=sb[full],
                    corrected_status=sg[full], native_crowded=tb[cut], corrected_crowded=tg[cut],
                    native_endpoint_warning=eb[cut], corrected_endpoint_warning=eg[cut],
                    roi_xywh=[x0+x,y0+y,side,side])
                record.update(file=base.with_suffix('.tif').relative_to(stage).as_posix(),
                              geometry=base.with_suffix('.npz').relative_to(stage).as_posix(),
                              decoded_sha256=_hash(data))
        count = Counter(r['route'] for r in manifest['blocks'])
        manifest['counts'] = {k:count[k] for k in ('native','extra','defer')}
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bicubic',type=Path)
    parser.add_argument('corrected',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--side',type=int,default=16)
    parser.add_argument('--margin',type=int,default=8)
    filters=parser.add_mutually_exclusive_group()
    filters.add_argument('--min-spacing',type=float,default=.25,
                         help='Reject closer horizontal or vertical neighbors, in voxels. Default 0.25.')
    filters.add_argument('--status-only',action='store_true',
                         help='For comparison, skip the spacing and rounded endpoint checks.')
    args=parser.parse_args()
    report=export(args.bicubic,args.corrected,args.output,side=args.side,margin=args.margin,
                  min_spacing=args.min_spacing,status_only=args.status_only)
    print(json.dumps(report['counts']))
