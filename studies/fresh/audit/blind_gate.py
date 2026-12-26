"""Read anonymous frozen geometry only, check every signed step without repair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from collections import defaultdict

import numpy as np

from acceptance import audit_field, DEFAULT
from rayguard.endpoint import rounded_endpoint_flags
from evidence.rounded import exact, verify
from evidence.rounded.synthetic import check_cases


def count(a):
    return int(np.count_nonzero(a))


def analyze(fields, entries, name, group, mesh_id, has_ct):
    p, n = fields['native'], fields[entries[0]+'_d']
    valid, t = fields['valid'], fields['offsets']
    if (p.dtype!=np.float32 or p.shape!=(128,128,3) or not valid.all()
            or t.dtype!=np.float32 or not np.array_equal(t,DEFAULT)
            or not np.array_equal(p, fields[entries[0]+'_p'])):
        raise ValueError('Unexpected anonymous geometry contract')
    box = (fields['lo_xyz'],fields['hi_xyz'])
    base=None
    for tag in entries:
        q, d = fields[tag+'_p'],fields[tag+'_d']
        masks={}
        gates=audit_field(p,n,valid,d,bounds=box,offsets=t,candidate_xyz=q,masks=masks)
        measured=verify.evaluate(q,d,valid,t)
        # These all-depth counts concern the complete geometric path on
        # actual rounded positions, independently of any CT support mask.
        full=measured['actual_ok'].all(0)
        separated=full & ~masks['near']
        if base is None:
            base=measured
            base_full=full
            base_sep=separated
        row=verify.compare(name,tag,measured,base)
        if row['model_cells']!=gates['after_cells']:
            raise ArithmeticError('Inconsistent analytical cell counts')
        if row['model_new_triangles']!=gates['errors']['new_triangles']:
            raise ArithmeticError('Inconsistent new bit counts')
        row.update(group=group,mesh=mesh_id,has_ct=int(has_ct),
                   rounded_full=count(full),rounded_full_lost=count(base_full & ~full),
                   rounded_full_gained=count(full & ~base_full),
                   rounded_separated=count(separated),rounded_separated_lost=count(base_sep & ~separated),
                   rounded_separated_gained=count(separated & ~base_sep),
                   rounded_incomplete_packed=count(masks['packed'] & ~full),
                   anchored=int(np.array_equal(q,p)),
                   max_center_shift=float(np.linalg.norm(q.astype(float)-p,axis=-1).max()),
                   gate_pass=int(gates['accepted']))
        for key,value in gates.items():
            if key not in ('errors','support_source','first_floor_violation','accepted'):
                row['gate_'+key]=value
        for key,value in gates['errors'].items():
            row['error_'+key]=value
        yield row


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['method'],r['group'],r['has_ct']].append(r)
        groups[r['method'],r['group'],'all'].append(r)
    for (method,group,ct),items in groups.items():
        out=dict(method=method,group=group,has_ct=ct,windows=len(items))
        for k in items[0]:
            if k in ('roi','method','mesh','group','has_ct'): continue
            vals=[a[k] for a in items]
            out[k]=(max if k in ('gate_max_tilt_degrees','max_center_shift','gate_offsets') else sum)(vals)
        yield out


def table(file,rows):
    with file.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__: raise ValueError('Run without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('handoff',type=Path)
    ap.add_argument('report',type=Path)
    args=ap.parse_args()
    config=json.loads(args.handoff.read_text(encoding='utf-8'))
    docs=args.handoff.parent
    output=args.report.resolve()
    output.mkdir(exist_ok=False,parents=True)
    started=time.perf_counter()
    exact.build(output)
    check_cases(exact.steps,rounded_endpoint_flags)
    print('Exact checker fixtures passed', flush=True)
    rows=[]
    sources=[Path(exact.__file__),Path(exact.__file__).with_name('exact.cpp'),
             Path(verify.__file__),Path(__file__),Path(__file__).with_name('acceptance.py')]
    stamps={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for entry in config['windows']:
        label=str(entry['window'])
        if Path(label).name!=label:
            raise ValueError('Expected an opaque window identifier')
        path=docs/'geometry'/(label+'.npz')
        stamps[label]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as f:
            items=list(analyze(f,config['arms'],label,entry['group'],entry['mesh'],entry['has_ct']))
        rows.extend(items)
        table(output/(label+'.csv'),items)
        print(label,len(items),'fields measured in',round(time.perf_counter()-started,1),'s elapsed',flush=True)
    table(output/'all.csv',rows)
    table(output/'summary.csv',list(aggregate(rows)))
    (output/'sha256.json').write_text(json.dumps(stamps,indent=2)+'\n')


if __name__=='__main__':
    main()

