"""Matched active methods and single-thread service timing."""
from time import perf_counter_ns,process_time_ns
from importlib import import_module
import numpy as np
from scipy.ndimage import gaussian_filter
from rayguard.grid import unit
from rayguard.guard import check,correct as guard
from rayguard.preserve import correct as preserve
from rayguard.fast import sample
from rayguard.sample import quantize
from evidence.methods import capped
from evidence.ablate import reject

DEPTH=13.5
T=np.arange(28,dtype=np.float32)-DEPTH

def preload(extra):
    global gate
    # Preload the active package before the gate loads its own checked header directory.
    from rounded_solver import gate
    loaded={}
    for name,entry in extra.items():
        module,func=entry['callable'].rsplit('.',1)
        loaded[name]=(getattr(import_module(module),func),entry.get('options',{}))
    return loaded

def propose(name,p,n,v,bounds,extra):
    if name in ('bicubic','linear'): return n,{}
    if name.startswith('gaussian_') and name not in extra:
        sigma=int(name.split('_')[1])
        d=capped(n,unit(gaussian_filter(n,(sigma,sigma,0))))
        if name.endswith(('_sequential','_simultaneous')):
            before=check(p,n,v,DEPTH)[0]
            d=reject(p,n,d,before,v,simultaneous=name.endswith('_simultaneous'))
        return d,{}
    if name in ('guard','preserve','guard_rounded','preserve_rounded'):
        strict=name.startswith('preserve')
        fn=preserve if strict else guard
        d=fn(p,n,v,DEPTH,lock_border=False)[0]
        if name.endswith('_rounded'):
            return gate.run(p,n,d,v,preserve=strict,repair=True,fast=True)
        return d,{}
    entry,options=extra[name]
    d,base=entry(p,n,v,DEPTH,lock_border=False,offsets=T,bounds=bounds,min_gap=.25,**options)
    return d,{}

def render(name,grid,box,bounds,extra,vol,origin):
    cpu0=process_time_ns()
    start=perf_counter_ns()
    p,n,v=grid.rays(box,'linear' if name=='linear' else 'bicubic')
    d,diagnostics=propose(name,p,n,v,bounds,extra)
    flags,lim=check(p,d,v,DEPTH,True)
    status=np.empty((28,*v.shape),np.uint8)
    for j,t in enumerate(T):
        status[j].fill(1)
        status[j][lim[...,int(t>=0)]>abs(t)]=3
    mid=perf_counter_ns()
    if vol is None:
        stack=None
    else:
        raw,inside=sample(vol,origin,p,d,T,v)
        stack=quantize(raw,vol.dtype)
        status[~inside]=0
    end=perf_counter_ns()
    cpu1=process_time_ns()
    if not v.all() or not status.all(): raise ValueError('Missing sample')
    if d.dtype!=np.float32 or d.shape!=n.shape or not np.isfinite(d).all():
        raise ValueError('Invalid direction field')
    if np.max(np.abs(np.linalg.norm(d,axis=-1)-1))>2e-5:
        raise ValueError('Non-unit direction')
    timing=dict(geometry_ns=mid-start,sampling_ns=end-mid if vol is not None else None,
                total_ns=end-start,cpu_ns=cpu1-cpu0)
    return dict(p=p,d=d,v=v,flags=flags,lim=lim,status=status,stack=stack,diagnostics=diagnostics),timing

def repeated(names,grid,box,bounds,extra,vol,origin,ordinal):
    rng=np.random.Generator(np.random.PCG64([20261226,4,ordinal]))
    warm={}
    measured={k:[] for k in names}
    for repeat in range(4):
        for pos,name in enumerate(rng.permutation(names).tolist()):
            result,timing=render(name,grid,box,bounds,extra,vol,origin)
            if repeat==0:
                warm[name]=result
                continue
            for key in ('p','d','v','flags','lim','stack','status'):
                if not np.array_equal(result[key],warm[name][key]):
                    raise RuntimeError('Non-repeatable field or sample')
            measured[name].append(dict(order=pos,**timing))
    return warm,measured
