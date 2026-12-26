"""Independent signed-layer check of exported geometry. No protected data emitted."""
import argparse
import csv
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import tifffile

from rayguard import guard
from rayguard.endpoint import rounded_endpoint_flags
from .exact import build, steps, incident, CORNER
from .synthetic import check_cases


def original_guard(checkout):
    """Compare with an already-built trusted local 9cfd93d checkout."""
    folder=checkout.resolve()/'rayguard'
    name='_reference_guard'
    spec=importlib.util.spec_from_file_location(name,folder/'__init__.py',
                                               submodule_search_locations=[str(folder)])
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return importlib.import_module(name+'.guard')


def bits(a):
    return int(np.bitwise_count(a).sum())
def cells(a):
    return int(np.count_nonzero(a))

def analytic(p,d,t):
    """Independent endpoint interpolation and stationary point test."""
    p,d=p.astype('d'),d.astype('d')
    low,high=p+t[0]*d,p+t[-1]*d
    flags=np.zeros(p.shape[:2],np.uint8)
    sides=np.zeros((2,*p.shape[:2]),np.uint8)
    h,w=p.shape[:2]
    slices=[np.s_[y:y+h-1,x:x+w-1] for y,x in CORNER]
    for m,i in enumerate(slices):
        j,k=slices[(m+1)%4],slices[m-1]
        u,v=low[j]-low[i],low[k]-low[i]
        U,V=high[j]-high[i],high[k]-high[i]
        x,y,z=np.cross(u,v),np.cross(U,V),np.cross(U-u,V-v)
        for corner in (i,j,k):
            c,f,a=[np.einsum('...i,...i->...',vec,d[corner]) for vec in (x,y,z)]
            bad=(c<=0)|(f<=0)|((a>abs(f-c))&((f-c-a)**2>=4*a*c))
            sides[0,:-1,:-1]|=(c<=0).astype('u1')<<m
            sides[1,:-1,:-1]|=(f<=0).astype('u1')<<m
            flags[:-1,:-1]|=bad.astype('u1')<<m
    return flags,sides

def geometry(path,mode):
    sub=path/mode
    with np.load(sub/'geometry.npz',allow_pickle=False) as record:
        a={k:record[k] for k in record.files}
    status=tifffile.imread(sub/'status.tif')
    if status.shape!=(28,80,80) or status.dtype!=np.uint8 or not np.isin(status,(1,3)).all():
        raise ValueError('Expected full CT support and uint8 status 1 or 3 at every site')
    t=a['offsets']
    expected_offsets=np.arange(28,dtype='f')-13.5
    if t.dtype!=np.float32 or not (np.array_equal(t,expected_offsets)
                                   or np.array_equal(t,expected_offsets[::-1])):
        raise ValueError('Expected 28 contiguous half-integer float32 offsets in either order')
    meta=json.loads((sub/'render.json').read_text(encoding='utf-8'))
    if not np.array_equal(t,meta['offsets_along_geometric_normal_voxels']):
        raise ValueError('Offset order differs between geometry and render metadata')
    # The signed determinant follows increasing physical depth in either
    # TIFF order. Reverse the associated status planes at the same time.
    if t[0]>t[-1]:
        a['offsets']=t=t[::-1].copy()
        status=status[::-1]
    ok=status==3
    expected=np.stack([a['limits'][...,int(t>0)]>abs(float(t)) for t in a['offsets']])
    assert np.array_equal(ok,expected)
    current=guard.check(a['xyz'],a['direction'],a['valid'],13.5,True)[1]
    assert np.array_equal(ok,np.stack([current[...,int(t>0)]>abs(float(t)) for t in a['offsets']]))
    assert a['valid'].all()
    assert a['direction'].dtype==np.float32 and a['xyz'].dtype==np.float32
    assert a['xyz'].shape==(80,80,3)
    # Only check TIFF dimensions here. Native intensity parity is a separate study.
    layers=sorted((sub/'layers').glob('*.tif'))
    assert len(layers)==28
    for layer in layers:
        with tifffile.TiffFile(layer) as f:
            assert f.pages[0].shape==(80,80)
    return a

def evaluate(p,d,v,t):
    ref,tips=analytic(p,d,t)
    actual=np.ascontiguousarray(p+d*t[:,None,None,None],np.float32)
    sides,full,prefix=steps(actual,v)
    end=np.stack((sides[0,0],sides[-1,1]))
    flags,limits=guard.check(p,d,v,13.5,True)
    if not np.array_equal(ref,flags):
        raise ArithmeticError('Independent analytical comparison differs')
    ok=np.stack([limits[...,int(z>0)]>abs(float(z)) for z in t])
    step_flags=np.bitwise_or.reduce(full)
    return dict(model=flags,tip_model=tips,tip=end,step=step_flags,all_sides=sides,
                actual_ok=~incident(prefix),ok=ok,
                interior_only=step_flags&~np.bitwise_or.reduce(sides,axis=(0,1)),
                tip_mismatch=end^rounded_endpoint_flags(p,d,t,v))

def compare(name,mode,r,base):
    model,trip,tip,step,ones=(r[k] for k in ('model','tip_model','tip','step','all_sides'))
    tip_or=tip[0]|tip[1]
    clear=base['model']==0
    cur=model==0
    rows=dict(roi=name,method=mode,model_cells=cells(model),model_triangles=bits(model),
              model_new_triangles=bits(model&~base['model']),
              rounded_tip_cells=cells(tip_or),rounded_tip_triangles=bits(tip_or),
              low_cells=cells(tip[0]),high_cells=cells(tip[1]),
              new_side_triangles=bits(tip&~base['tip']),
              new_tip_triangles=bits(tip_or&~(base['tip'][0]|base['tip'][1])),
              new_tip_cells=cells((tip_or!=0)&(base['tip'][0]==0)&(base['tip'][1]==0)),
              tip_clear_on_target_model=cells((tip_or!=0)&cur),tip_clear_on_both_models=cells((tip_or!=0)&cur&clear),
              tip_roundoff_only_triangle_sides=bits(tip&~trip),
              tip_exact_diagnostic_disagreement=bits(r['tip_mismatch']),
              rounded_span_cells=cells(step),rounded_span_triangles=bits(step),
              rounded_span_new_triangles=bits(step&~base['step']),
              rounded_span_new_cells=cells((step!=0)&(base['step']==0)),
              rounded_span_analytical_clear_cells=cells((step!=0)&cur),
              rounded_span_analytical_clear_triangles=bits(step&~model),
              rounded_span_analytical_warn_roundclear=cells((step==0)&~cur),
              rounded_span_interior_only=bits(r['interior_only']),
              all_step_sides=bits(ones),all_side_new=bits(ones&~base['all_sides']),
              model_warning_samples=cells(~r['ok']),actual_warning_samples=cells(~r['actual_ok']),
              rounded_positive_to_warning=cells(base['actual_ok']&~r['actual_ok']),
              rounded_warning_to_positive=cells(~base['actual_ok']&r['actual_ok']),
              recorded_clear_rounded_warning=cells(r['ok']&~r['actual_ok']),
              recorded_warning_rounded_clear=cells(~r['ok']&r['actual_ok']))
    return rows


def check_export(path, old, include_preserve=False, demo=False):
    name='trial841' if demo else path.name
    bic=geometry(path,'bicubic')
    p,n,v,t=(bic[k] for k in ('xyz','direction','valid','offsets'))
    assert np.array_equal(n,bic['original'])
    base=evaluate(p,n,v,t)
    assert np.array_equal(base['model'],bic['after'])
    yield compare(name,'bicubic',base,base)
    for mode in (('guard','preserve') if include_preserve else ('guard',)):
        data=geometry(path,mode)
        info=json.loads((path/mode/'render.json').read_text())
        if demo:
            assert info['roi_xywh']==[600,1760,80,80]
        assert info['mode']==mode and np.array_equal(p,data['xyz'])
        assert np.array_equal(n,data['original']) and np.array_equal(t,data['offsets'])
        d=data['direction']
        after=evaluate(p,d,v,t)
        assert np.array_equal(data['before'],base['model'])
        assert np.array_equal(after['model'],data['after'])
        if mode=='guard':
            for implementation in [guard]+([old] if old else []):
                result,flags=implementation.correct(p,n,v,13.5)
                if 'rounded_gate' in info:
                    from rayguard.rounded_gate import repair
                    result,_=repair(p,n,result,v,t,mode='guard',exhaustive=True)
                assert np.array_equal(result,d), f'Direction mismatch on {name}'
                assert np.array_equal(flags,base['model'])
                assert np.array_equal(implementation.check(p,result,v,13.5)[0],after['model'])
        if demo:
            for side,y,x in zip(*np.nonzero((after['tip']!=0)&(after['model']==0))):
                print('841 model-clear rounded warning: side, local x, local y, mask',
                      int(side),int(x),int(y),int(after['tip'][side,y,x]))
        yield compare(name,mode,after,base)


def report(dst,rows):
    with dst.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for tag in dict.fromkeys(r['method'] for r in rows):
        for control in [False,True]:
            selected=[r for r in rows if r['method']==tag and r['roi'].endswith('control')==control]
            if not selected:
                continue
            names=['model_cells','rounded_tip_cells','rounded_span_cells',
                   'rounded_span_new_triangles','rounded_span_new_cells',
                   'recorded_clear_rounded_warning','recorded_warning_rounded_clear',
                   'tip_exact_diagnostic_disagreement']
            print(dst.name,tag,'controls' if control else 'bends',len(selected),
                  {k:sum(r[k] for r in selected) for k in names},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',type=Path,help='Saved PHerc. 841 demo directory')
    parser.add_argument('--operator',type=Path,help='Saved 25-window operator export directory')
    parser.add_argument('--original',type=Path,help='Optional local built checkout at 9cfd93d')
    parser.add_argument('--preserve',action='store_true',help='Analyze saved preserve fields too')
    parser.add_argument('--out',type=Path,required=True,help='New report directory')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Run Python with assertions enabled')
    if args.original and not (args.demo or args.operator):
        parser.error('--original requires --demo or --operator')
    if args.preserve and not args.operator:
        parser.error('--preserve requires --operator')
    start=time.perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    build(args.out.resolve())
    check_cases(steps,rounded_endpoint_flags)
    print('Exact synthetic checks passed')
    old=original_guard(args.original) if args.original else None
    if args.demo:
        report(args.out/'review841.csv',list(check_export(args.demo,old,demo=True)))
    if args.operator:
        names={f'{k}-{s}' for k in ('0009B','0139','0343P','0500P2','1447')
               for s in ('50','75','90','max','control')}
        rows=[]
        for name in sorted(names):
            rows.extend(check_export(args.operator/name,old,args.preserve))
        report(args.out/'actual.csv',[r for r in rows if r['method']!='preserve'])
        if args.preserve:
            report(args.out/'preserve.csv',[r for r in rows if r['method']=='preserve'])
    if old:
        print('Supplied reference and candidate guard fields agree with the evaluated exports')
    print('Elapsed seconds',round(time.perf_counter()-start,3))

if __name__=='__main__':
    main()
