"""Offline reproduction of optional rounded-trajectory repair on the two opened panels."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import hashlib
import json
import warnings

import numpy as np
import tifffile

from evidence.ablate import reject
from evidence.block_study import original_cases, additional_cases
from evidence.boxes.physical_boxes import read_crop
from evidence.ct_validation import evaluate
from evidence.methods import arms
from evidence.rounded import exact
from rayguard.backproject import backproject
from rayguard.guard import check
from rayguard.preserve import correct as strict_solver
from rayguard.profiles import extract
from rayguard.render import render
from rayguard.rounded_gate import repair

T = np.arange(28,dtype='f')-13.5
HERE = Path(__file__).resolve().parent


def geometry(p,d,valid):
    endpoints,steps,prefix = exact.steps(p + T[:,None,None,None]*d,valid)
    return np.bitwise_or.reduce(steps), ~exact.incident(prefix), endpoints[0,0]|endpoints[-1,1]


def fields(grid,box):
    initial = arms(grid,box)
    p,n = initial['bicubic']
    valid = np.ones((80,80),bool)
    flags = check(p,n,valid,13.5)[0]
    proposals = {k:initial[k] for k in ('bicubic','linear','gauss10','guard')}
    proposals['gauss10_rollback'] = p,reject(p,n,initial['gauss10'][1],flags,valid,True)
    proposals['preserve'] = p,strict_solver(p,n,valid,13.5)[0]
    for mode in ('guard','preserve'):
        for strategy in ('reset','local'):
            args = dict(mode=mode,reset_only=strategy=='reset')
            field,stats = repair(p,n,proposals[mode][1],valid,T,**args)
            full,audit = repair(p,n,proposals[mode][1],valid,T,exhaustive=True,**args)
            np.testing.assert_array_equal(full,field)
            if stats['violations'] != audit['violations']:
                raise ValueError('Fast and exhaustive violations differ')
            proposals[mode+'_'+strategy] = p,field
    return proposals,valid


def exported(tmp,grid,patch,q,d,valid,ct,origin,name,physical):
    # The probe consumes the exact field and the unmodified TIFF writer.
    # Recheck the actual integrated API on every nonidentical local repair.
    if name in ('bicubic','linear','guard','preserve') or name.endswith('_local'):
        mode = name.removesuffix('_local')
        info = render(grid,ct,patch['box'],tmp/'stack',mode=mode,origin=origin,
                      rounded_gate=name.endswith('_local'))
    else:
        class Raster:
            size = grid.size
            def rays(self,roi,mode):
                return q,d,valid
        info = render(Raster(),ct,patch['box'],tmp/'stack',mode='comparison',origin=origin)
    if info['supported_samples']!=179200:
        raise ValueError('Incomplete sample budget')
    with np.load(tmp/'stack/geometry.npz') as g:
        np.testing.assert_array_equal(g['direction'],d)
        np.testing.assert_array_equal(g['xyz'],q)
    stack = np.stack([tifffile.imread(p) for p in sorted((tmp/'stack/layers').glob('*.tif'))])
    status = tifffile.imread(tmp/'stack/status.tif')
    packed = extract(tmp/'stack',tmp/'selected.npz')
    with np.load(tmp/'selected.npz') as g:
        keep = (g['rejection_bits']==0)[8:72,8:72]
    rec = dict(screened_profiles=packed['accepted'])
    for side in (16,32):
        k=64//side
        rec['blocks_'+str(side)] = int(keep.reshape(k,side,k,side).all((1,3)).sum())
    if physical is not None:
        lo = np.asarray(physical[:3])[::-1]-origin
        truth = ct[tuple(map(slice,lo,lo+24))].astype(float)
        if truth.shape!=(24,24,24):
            raise ValueError('Truncated target')
        for method in ('idw','nearest'):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Incomplete coverage:.*',category=RuntimeWarning)
                backproject(tmp/'stack',tmp/method,physical,method=method)
            estimate,ok = read_crop(tmp/method)
            rec[method+'_covered'] = int(ok.sum())
            rec[method+'_within_5'] = int(np.count_nonzero(ok & (np.abs(estimate-truth)<=5)))
    return stack,status,rec


def window(grid,source,label,patch,ct,origin,output,boxes):
    key = source['id']
    physical = None if boxes is None else boxes[key+'-'+label]['box']
    proposals,valid = fields(grid,patch['box'])
    positions,n = proposals['bicubic']
    flags,prior = check(positions,n,valid,13.5,True)
    baseline,original_ok,original_tips = geometry(positions,n,valid)
    records,inputs,states,seen = {},{},{},{}
    for name,(q,d) in proposals.items():
        identity = hashlib.sha256(q.tobytes()+d.tobytes()).hexdigest()
        if identity in seen:
            twin = seen[identity]
            inputs[name] = inputs[twin]
            states[name] = states[twin]
            rec = records[twin].copy()
        else:
            seen[identity]=name
            current,good,tips = geometry(q,d,valid)
            a,limits = check(q,d,valid,13.5,True)
            rec = dict(mesh=key,window=label,method=name,analytical_cells=int(np.count_nonzero(a)),
                       analytical_new=int(np.bitwise_count(a & ~flags).sum()),
                       contracted=int(np.count_nonzero((limits<prior)&(limits<=13.5))),
                       rounded_cells=int(np.count_nonzero(current)),
                       rounded_new_triangles=int(np.bitwise_count(current & ~baseline).sum()),
                       rounded_new_cells=int(np.count_nonzero((current!=0)&(baseline==0))),
                       rounded_gained=int(np.count_nonzero(good & ~original_ok)),
                       rounded_lost=int(np.count_nonzero(~good & original_ok)),
                       full_profiles=int(good.all(0).sum()),
                       new_tip_union_cells=int(np.count_nonzero((tips!=0)&(original_tips==0))))
            with TemporaryDirectory(dir=output) as folder:
                stack,states[name],details = exported(Path(folder),grid,patch,q,d,valid,ct,origin,name,physical)
                inputs[name] = q-origin[::-1],d,stack
                rec.update(details)
        if name.endswith(('_reset','_local')):
            if rec['rounded_new_triangles'] or rec['analytical_new']:
                raise ArithmeticError('Unexpected full-range violation')
            if name.startswith('preserve') and (rec['rounded_lost'] or rec['contracted']):
                raise ArithmeticError('Unexpected contraction')
            parent = name.split('_')[0]
        else:
            parent = name
        rec.update(method=name,field_sha256=identity,edited_rays=int(np.any(d!=proposals[parent][1],axis=-1).sum()),
                   changed_ct=int(np.count_nonzero(inputs[name][2]!=inputs[parent][2])),
                   changed_status=int(np.count_nonzero(states[name]!=states[parent])))
        records[name]=rec
    core=np.zeros((80,80),bool)
    core[20:60,20:60]=True
    scores=evaluate(ct,inputs['bicubic'][0],T,{k:inputs[k] for k in seen.values()},core)['methods']
    for name,rec in records.items():
        score=scores[seen[rec['field_sha256']]]['all']
        rec.update(mae=score['mae'],targets=score['n'],
                   gain_pct=100*(1-score['mae']/scores['bicubic']['all']['mae']))
    return list(records.values())


def run(cache,output,original):
    output.mkdir(parents=True,exist_ok=False)
    exact.build(output)
    boxes=None if original else json.loads((HERE/'boxes/tables/boxes.json').read_text())
    cases=original_cases(cache) if original else additional_cases(cache)
    rows=[]
    for args in cases:
        rows.extend(window(*args,output,boxes))
        print(args[1]['id'],args[2],'checked',flush=True)
    if len(rows)!=(160 if original else 250):
        raise ValueError('Incomplete evaluation')
    with (output/'scores.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for mode in dict.fromkeys(r['method'] for r in rows):
        part=[r for r in rows if r['method']==mode and r['window']!='control']
        keys=['rounded_cells','rounded_new_triangles','rounded_gained','rounded_lost',
              'edited_rays','changed_ct','screened_profiles','blocks_16','blocks_32']
        if not original:
            keys.extend(('idw_within_5','nearest_within_5'))
        print(mode,{k:sum(r[k] for r in part) for k in keys},flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('cache',type=Path)
    args.add_argument('output',type=Path)
    args.add_argument('--original',action='store_true')
    opts=args.parse_args()
    run(opts.cache,opts.output,opts.original)
