"""Full-mesh geometry and volume-extent check, no CT chunk reads or downloads.

Run this file by path so --root selects the loaded RayGuard checkout.
Use a built v1 checkout for the original methods. With --strict use the
built v2 checkout containing the frozen preserve solver.
"""
import argparse, csv, json, sys, time
from collections import Counter
from pathlib import Path
# Running this file by path puts evidence/ first. Keep its select.py from
# shadowing the Python standard library's select extension during SciPy import.
if __name__=='__main__' and sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
    del sys.path[0]
import numpy as np
from scipy.ndimage import gaussian_filter

METHODS=('bicubic','guard','linear','gauss10')
DEPTH=13.5


def encode(lim):
    # 15 is a neutral element if that tile had no incident triangle.
    return np.where(lim<0,15,np.clip(np.ceil(lim-0.5),0,14)).astype(np.uint8)


def disjoint(a,side):
    h,w=a.shape
    ny,nx=h//side,w//side
    return a[:ny*side,:nx*side].reshape(ny,side,nx,side).all((1,3))


def coverage(key,masks,valid,totals):
    rows=[]
    by_method={}
    for name,code in masks.items():
        ok=(code[...,0]==14)&(code[...,1]==14)&valid
        by_method[name]=ok
        native=masks['bicubic']
        short=added=lost=0
        for y in range(0,valid.shape[0],256):
            ns = native[y:y+256]
            gs = code[y:y+256]
            assert np.array_equal(ns==15,gs==15)
            delta=gs.astype(np.int16)-ns
            short+=int(np.count_nonzero(delta<0))
            added+=int(np.maximum(delta,0).sum())
            lost+=int(np.maximum(-delta,0).sum())
        for side in (1,16,32,64,128):
            if side==1:
                allvalid=valid
                prior=by_method['bicubic']
                passed=ok
            else:
                allvalid=disjoint(valid,side)
                prior=disjoint(by_method['bicubic'],side)
                passed=disjoint(ok,side)
            assert not np.any(passed & ~allvalid)
            rec=dict(scroll=key,method=name,side=side,denominator=int(allvalid.sum()),
                     passed=int(passed.sum()),gained=int(np.count_nonzero(passed & ~prior)),
                     lost=int(np.count_nonzero(prior & ~passed)),shorter_sides=short if side==1 else 0,
                     new_offsets=added if side==1 else 0,lost_offsets=lost if side==1 else 0,
                     fold_cells=totals[name] if side==1 else 0)
            rows.append(rec)
            if name in ('guard','preserve'):
                assert rec['lost']==0
            if name=='preserve':
                assert rec['lost_offsets']==rec['shorter_sides']==0
    return rows


def sweep(grid,shape,key,*,step=640,box=None):
    timed=time.monotonic()
    if box is None:
        x0=y0=0
        width,height=grid.size
    else:
        x0,y0,width,height=box
    merged={k:np.full((height,width,2),15,np.uint8) for k in METHODS}
    ok=np.zeros((height,width),bool)
    totals=Counter()
    if box:
        all_fields={k:np.zeros((height,width,3),np.float32) for k in METHODS}
        all_centers={k:np.zeros((height,width,3),np.float32) for k in METHODS}
    for y in range(0,height-1,step):
        for x in range(0,width-1,step):
            w,h=min(step+1,width-x),min(step+1,height-y)
            left,top=max(0,x-40),max(0,y-40)
            roi=x0+x,y0+y,w,h
            big=x0+left,y0+top,min(width,x+w+40)-left,min(height,y+h+40)-top
            op,od,ov=grid.rays(big)
            sl=np.s_[y-top:y-top+h,x-left:x-left+w]
            p,n,v=op[sl],od[sl],ov[sl]
            if not v.any(): continue
            b,base=correct(p,n,v,DEPTH,lock_border=True)
            if cfg.strict:
                variants=[('bicubic',p,n),('preserve',p,b)]
            else:
                q,l,alt=grid.rays(roi,'linear')
                assert np.array_equal(alt,v)
                z=capped(n,unit(gaussian_filter(od,(10,10,0))[sl]))
                variants=[('bicubic',p,n),('guard',p,b),('linear',q,l),('gauss10',p,z)]
            key2=np.s_[y:y+h,x:x+w]
            ok[key2]|=v
            for name,centers,rays in variants:
                center=centers[v]
                # Check the actual extreme sample positions in XYZ voxel coordinates.
                displacement=DEPTH*np.abs(rays[v])
                if not ((center-displacement>=0).all() and (center+displacement<=shape-1).all()):
                    raise ValueError(f'Out-of-volume endpoint {key} {name} {roi}')
                cells,lim=check(centers,rays,v,DEPTH,True)
                if name in ('guard','preserve'):
                    assert not np.any(cells & ~base)
                    assert np.max(np.abs(np.linalg.norm(rays[v],axis=-1)-1)) < 2e-6
                if name=='preserve':
                    assert not np.any((lim<prior)&(lim<=DEPTH))
                if name=='bicubic':
                    assert np.array_equal(cells,base)
                    prior=lim
                totals[name]+=int(np.count_nonzero(cells))
                layer=merged[name][key2]
                np.minimum(layer,encode(lim),out=layer)
                if box:
                    for a,big_a in [(rays,all_fields[name]),(centers,all_centers[name])]:
                        target=big_a[key2]
                        if x: assert np.array_equal(target[:,0],a[:,0])
                        if y: assert np.array_equal(target[0],a[0])
                        target[:]=a
        if not box:
            print(key,y,height,totals['bicubic'],totals[METHODS[1]],round(time.monotonic()-timed,1),flush=True)
    if box:
        for name in METHODS:
            cells,lim=check(all_centers[name],all_fields[name],ok,DEPTH,True)
            assert np.array_equal(encode(lim),merged[name]), name
            assert totals[name]==np.count_nonzero(cells)
        print(key,'seam check',box,step,'OK',flush=True)
        return
    for name in METHODS:
        if name=='preserve': continue
        ref=expected[key,name]
        assert np.count_nonzero(ok)==int(ref['pixels'])
        assert totals[name]==int(ref['fold_cells']),(key,name,totals[name],ref['fold_cells'])
    rows=coverage(key,merged,ok,totals)
    print(key,'complete in',round(time.monotonic()-timed,1),flush=True)
    return rows


def save(out,rows):
    with out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Built checkout of the selected release')
    parser.add_argument('--cache',type=Path,required=True,help='Published v1 benchmark cache')
    parser.add_argument('--out',type=Path,required=True,help='New directory for CSV results')
    parser.add_argument('--strict',action='store_true',help='Use the frozen v2 preserve solver')
    parser.add_argument('--smoke',action='store_true',help='Only verify joins on the four 80 x 80 regions')
    cfg=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    sys.path.insert(0,str(cfg.root.resolve()))
    from evidence import data
    from evidence.methods import capped
    from rayguard.grid import Grid,unit
    from rayguard.guard import check,correct
    if cfg.strict:
        from rayguard.preserve import correct
        METHODS=('bicubic','preserve')
    original=data.fetch
    def offline(cache,key,limit=16_000_000):
        if key not in data.PINS or not (cache/key).is_file():
            raise FileNotFoundError(key)
        return original(cache,key,limit)
    data.fetch=offline
    expected={(r['mesh'],r['method']):r for r in csv.DictReader((cfg.root/'evidence/results/whole.csv').read_text().splitlines())}
    patches=json.loads((cfg.root/'evidence/patches.json').read_text())
    if not cfg.smoke:
        cfg.out.mkdir(parents=True)
    results=[]
    for key in ('0800','0009B','0841','1447'):
        grid=Grid.read(data.mesh(cfg.cache,key))
        shape=np.array(json.loads(data.fetch(cfg.cache,data.SOURCES[key]['volume']+'.zarray').read_text())['shape'][::-1])
        sweep(grid,shape,key,step=27,box=patches[key]['patches'][0]['box'])
        if cfg.smoke:
            continue
        part=cfg.out/(key+'.csv')
        new=sweep(grid,shape,key)
        save(part,new)
        results.extend(new)
    if cfg.smoke:
        sys.exit(0)
    for method in METHODS:
        for side in (1,16,32,64,128):
            subset=[r for r in results if int(r['side'])==side and r['method']==method]
            assert len(subset)==4
            row=dict(scroll='ALL',method=method,side=side)
            row.update({k:sum(int(r[k]) for r in subset) for k in list(subset[0])[3:]})
            print(row,flush=True)
            results.append(row)
    save(cfg.out/'summary.csv',results)
