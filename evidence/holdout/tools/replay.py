"""Evaluate all preselected ROIs with v1's original CT decoder and independent guards."""
from pathlib import Path
import argparse, importlib, itertools, json, os, time, traceback

import numpy as np
from scipy.ndimage import gaussian_filter
from audit import depth_metrics, triangle_metrics, intensity_check
from extra import interval_changes, compare_independent
from stage import load_selection
from pinned import CACHE, LOCK, ROOT, rows, sha, write

from rayguard.grid import Grid, unit
from rayguard.guard import check, correct as v1
from rayguard.sample import sample, quantize
from evidence.benchmark import DEPTHS, geometry
from evidence.ct_validation import evaluate
from evidence.methods import capped
from evidence.ablate import reject

SELECTION_SHA='20dba4a2fba87f77c8c0a459e2589e4b0adea8daaa398d620c2971eaf61513b9'
THRESHOLD=13.5
def extract(row,patch,objects):
    if not patch['ct']:
        return None,None
    start,end=np.asarray(patch['start']),np.asarray(patch['end'])
    volume=np.empty(end-start,np.uint8)
    count=0
    for chunk in patch['chunks']:
        name=row['volume']+'/'.join(map(str,chunk))
        raw=(CACHE/name).read_bytes()
        if sha(raw)!=objects['ct'][name]:
            raise IOError('invalid CT hash')
        pos=np.asarray(chunk)*128
        lo,hi=np.maximum(start,pos),np.minimum(end,pos+128)
        sel=tuple(map(slice,lo-start,hi-start))
        local=tuple(map(slice,lo-pos,hi-pos))
        volume[sel]=np.frombuffer(raw,np.uint8).reshape(128,128,128)[local]
        count+=int(np.prod(hi-lo))
    assert count==volume.size
    return volume,start

def run_candidate(fn,p,d,v,before):
    a,b,m=p.copy(),d.copy(),v.copy()
    result,flags=fn(a,b,m,THRESHOLD)
    if not np.array_equal(a,p) or not np.array_equal(b,d) or not np.array_equal(m,v):
        raise ValueError('candidate mutated inputs')
    if not np.array_equal(flags,before):
        raise ValueError('candidate baseline differs from independent v1 flags')
    if result.shape!=p.shape or result.dtype!=np.float32 or not np.isfinite(result).all():
        raise ValueError('candidate must return finite float32 direction field')
    return result

def methods(g,patch,fn):
    p,n,v=g.rays(patch['box'])
    q,m,w=g.rays(patch['box'],'linear')
    assert v.all() and w.all()
    flags,limits=check(p,n,v,THRESHOLD,True)
    assert np.count_nonzero(flags)==patch['cells'] and np.count_nonzero(flags[20:60,20:60])==patch['core']
    smooth=capped(n,unit(gaussian_filter(n,(10,10,0))))
    gaussian=reject(p,n,smooth,flags,v,simultaneous=True)
    first=run_candidate(v1,p,n,v,flags)
    second=run_candidate(fn,p,n,v,flags)
    all_methods=dict(bicubic=(p,n),linear=(q,m),gaussian=(p,gaussian),v1=(p,first),candidate=(p,second))
    return all_methods,v,flags,limits

def record(g,patch,fn,vol,o,ablation=None):
    probes,v,flags,limits=methods(g,patch,fn)
    p,n=probes['bicubic']
    core=np.zeros(v.shape,bool)
    core[20:60,20:60]=True
    residual=np.zeros_like(core)
    reports={}
    explorer={}
    if ablation is not None:
        probes["exploratory_gaussian"]=p,run_candidate(ablation,p,n,v,flags)
    stacks={}
    for name,(q,d) in probes.items():
        after,lim=check(q,d,v,THRESHOLD,True)
        if name=='v1':
            residual=core&(lim.min(-1)<=THRESHOLD)
        explorer[name]=interval_changes(limits,lim)
        independently=np.full_like(lim,THRESHOLD+1.)
        extra=triangle_metrics(q,d,after,flags,independently)
        explorer[name].update(compare_independent(lim,independently,DEPTHS))
        if name=='bicubic':
            independent_baseline=independently
        compare=interval_changes(independent_baseline,independently)
        explorer[name].update(independent_sides_shorter=compare['clipped_sides_shorter'],
                              independent_sides_shorter_above_1e_9=compare['clipped_sides_shorter_above_1e_9'],
                              independent_worst_side_loss=compare['worst_side_loss'])
        extra.update(depth_metrics(limits,lim,DEPTHS))
        if vol is not None:
            raw,ok=sample(vol,o,q,d,DEPTHS)
            if not ok.all():
                raise ValueError('missing CT samples')
            stack=quantize(raw,vol.dtype)
            stacks[name]=q-o[::-1],d,stack
            baseline=stacks['bicubic'][2]
            result=geometry(q,d,p,n,stack,baseline,core,flags)
            result.update(intensity_check(vol,o,q,d,DEPTHS,raw,stack))
            result.update(stack_changed=int(np.count_nonzero(stack!=baseline)),
                          raw_mean=float(raw.mean()),raw_std=float(raw.std()))
        else:
            # Geometry-only records never include signal metrics.
            placeholder=np.zeros((28,*v.shape),np.uint8)
            result=geometry(q,d,p,n,placeholder,placeholder,core,flags)
            del result['peak_jump'],result['close_and_similar']
        result.update(extra)
        if name in ('v1','candidate','gaussian','exploratory_gaussian'):
            result['violation']=bool(result['center_max'] or result['tilt_max']>=10 or
                                     result['new_triangles'] or result['rays_lost'])
        reports[name]=result
    report=dict(geometry=reports,residual_core_rays=int(residual.sum()),exploratory_intervals=explorer)
    if vol is not None:
        report['decoder']=evaluate(vol,p-o[::-1],DEPTHS,stacks,core)
        if residual.any():
            try:
                report['residual']=evaluate(vol,p-o[::-1],DEPTHS,stacks,residual)
            except ValueError as exc:
                if 'no reference targets' not in str(exc):
                    raise
                report['residual_error']=str(exc)
    return report

def run(module,output,object_sha,extra=None):
    if os.environ.get('BLIND_DOWNLOAD')=='1':
        raise OSError('offline replay only')
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise FileExistsError(output)
    obj=LOCK/'objects.json'
    assert sha(obj.read_bytes())==object_sha
    objects=json.loads(obj.read_text())
    selection=load_selection(SELECTION_SHA)
    assert objects['selection']==SELECTION_SHA and set(objects['ct'])==set(selection['chunks'])
    fn=importlib.import_module(module).correct
    ablation=getattr(importlib.import_module(extra.rsplit('.',1)[0]),extra.rsplit('.',1)[1]) if extra else None
    output.mkdir(parents=True)
    index=dict(objects=object_sha,selection=SELECTION_SHA,api=module,exploratory_api=extra,files={})
    for row in rows:
        key=row['id']
        grid=Grid.read(CACHE/row['mesh'])
        for label,patch in selection['selections'][key]['kept'].items():
            name=key+'-'+label
            dest=output/(name+'.json')
            t=time.perf_counter()
            try:
                vol,o=extract(row,patch,objects)
                rec=record(grid,patch,fn,vol,o,ablation)
                rec['ok']=True
            except Exception as exc:
                rec=dict(ok=False,detail=str(exc),trace=traceback.format_exc())
            rec.update(id=key,label=label)
            write(dest,rec)
            index['files'][dest.name]=sha(dest.read_bytes())
            print(name,rec['ok'],round(time.perf_counter()-t,3),flush=True)
    write(output/'index.json',index)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('module')
    ap.add_argument('output',type=Path)
    ap.add_argument('object_sha')
    ap.add_argument('--exploratory',help='importable corrected Gaussian ablation function')
    opts=ap.parse_args()
    run(opts.module,opts.output,opts.object_sha,opts.exploratory)
