"""Give capped Gaussian directions the identical rounded postprocess after each analytical rollback."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import hashlib
import json
import numpy as np

from evidence.ablate import reject
from evidence.block_study import additional_cases
from evidence.methods import arms
from evidence.rounded import exact
from evidence.rounded_gate_study import T, HERE, exported, geometry
from rayguard.guard import check
from rayguard.preserve import constrain
from rayguard.rounded_gate import repair


def run(work,output):
    output.mkdir(parents=True)
    exact.build(output)
    boxes=json.loads((HERE/'boxes/tables/boxes.json').read_text())
    rows=[]
    for grid,source,label,patch,ct,origin in additional_cases(work):
        key=source['id']
        box=patch['box']
        f=arms(grid,box)
        p,n=f['bicubic']
        g=f['gauss10'][1]
        v=np.ones((80,80),bool)
        flags,prior=check(p,n,v,13.5,True)
        old,ok,tips=geometry(p,n,v)
        proposals={'simultaneous':reject(p,n,g,flags,v,True),
                   'sequential':reject(p,n,g,flags,v,False),
                   'continuous':constrain(p,n,v,13.5,g,sweeps=0)[0]}
        dedup={}
        for name,d in proposals.items():
            mode='preserve' if name=='continuous' else 'guard'
            fixed,_=repair(p,n,d,v,T,mode=mode)
            for post,field in [('before',d),('repaired',fixed)]:
                token=hashlib.sha256(field.tobytes()).hexdigest()
                if token not in dedup:
                    a,lim=check(p,field,v,13.5,True)
                    counts,positive,ends=geometry(p,field,v)
                    rec=dict(analytical_cells=int(np.count_nonzero(a)),
                             model_new_triangles=int(np.bitwise_count(a&~flags).sum()),
                             contracted_sides=int(((lim<=13.5)&(lim<prior)).sum()),
                             rounded_cells=int(np.count_nonzero(counts)),
                             rounded_new_triangles=int(np.bitwise_count(counts&~old).sum()),
                             rounded_lost=int((ok&~positive).sum()),rounded_gained=int((positive&~ok).sum()))
                    with TemporaryDirectory(dir=output) as tmp:
                        _,_,extra=exported(Path(tmp),grid,patch,p,field,v,ct,origin,'gaussian',boxes[key+'-'+label]['box'])
                    rec.update(extra)
                    dedup[token]=rec
                r=dict(mesh=key,window=label,proposal=name,stage=post,
                       edited=int(np.any(field!=d,axis=-1).sum()),**dedup[token])
                if r['model_new_triangles'] or post=='repaired' and r['rounded_new_triangles']:
                    raise ArithmeticError('Constraint mismatch')
                if post=='repaired' and name=='continuous' and (r['contracted_sides'] or r['rounded_lost']):
                    raise ArithmeticError('Preservation mismatch')
                rows.append(r)
        print(key,label,'verified',flush=True)
    with (output/'matched.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for name in proposals:
        for stage in ('before','repaired'):
            active=[r for r in rows if r['window']!='control' and r['proposal']==name and r['stage']==stage]
            print(name,stage,{k:sum(r[k] for r in active) for k in list(rows[0])[4:]},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    opts=parser.parse_args()
    run(opts.work,opts.output)
