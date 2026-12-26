"""Produce patch-level and equal-mesh reports without pooling CT voxels."""
from pathlib import Path
from collections import defaultdict
import csv
import statistics
import json
from pinned import rows,sha,write

MEASURES=('mae','variation_mae','nearest_mae','rmse','target_fraction_hit',
          'mean_distance','fraction_farther_than_one')
TOTALS=('cells','core_cells','triangles','new_cells','new_triangle_sites',
        'new_triangles','rays_at_risk','rays_lost','rays_gained','samples_lost',
        'samples_gained','previously_partial_now_empty','previously_partial_losing_any',
        'close','close_and_similar','peak_jump','changed','above10','independent_disagreement',
        'ambiguous_disagreement','stack_changed','above_half','above_half_plus_1e_4')
MAXIMA=('tilt_max','center_max','maximum_raw_delta','maximum_quantized_delta')
def emit(path,recs):
    if not recs: return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for x in recs for k in x)))
        writer.writeheader()
        writer.writerows(recs)

def read(folder):
    idx=json.loads((folder/'index.json').read_text())
    all_rows=[]
    for name,expected in idx['files'].items():
        p=folder/name
        assert sha(p.read_bytes())==expected
        rec=json.loads(p.read_text())
        if not rec['ok']:
            raise ValueError(f'Failed evaluation {name}. Report this before summary.')
        all_rows.append(rec)
    return all_rows

def groups(recs):
    prior={r['id']:'previous_scan' if r['prior_volume'] else 'new_scan' for r in rows}
    for typ in ('bend','control'):
        sample=[r for r in recs if (r['label']=='control')==(typ=='control')]
        if not sample: continue
        for which in ('all','new_scan','previous_scan',*prior):
            sub=[r for r in sample if which in ('all',prior.get(r['id'],'synthetic'),r['id'])]
            if sub: yield typ,which,sub

def mean_by_mesh(rows):
    grouped=defaultdict(list)
    for key,val in rows:
        if val is not None: grouped[key].append(val)
    return statistics.mean(statistics.mean(v) for v in grouped.values()) if grouped else None

def paired(sub,a,b,decoder='decoder',group='all',which='mae'):
    pair=[]; worst=ident=None; undef=0
    for rec in sub:
        if decoder not in rec: continue
        methods=rec[decoder]['methods']
        x=methods[a][group].get(which)
        y=methods[b][group].get(which)
        if x is None or not y:
            undef+=1
            continue
        improvement=100*(y-x)/y
        pair.append((rec['id'],improvement))
        if worst is None or improvement<worst:
            worst=improvement
            ident=rec['id']+'-'+rec['label']
    return dict(gain_percent=mean_by_mesh(pair),worst_percent=worst,worst_window=ident,n=len(pair),
                wins=sum(1 for _,x in pair if x>0),ties=sum(1 for _,x in pair if x==0),
                losses=sum(1 for _,x in pair if x<0),undefined=undef)
def aggregate(recs,out):
    out.mkdir(parents=True,exist_ok=True)
    patches=[]; groupsummary=[]; comparisons=[]; bydepth=[]; intervals=[]; totals=[]
    arms=list(recs[0]['geometry'])
    for r in recs:
        for label in arms:
            geom=r['geometry'][label]
            intervals.append(dict(id=r['id'],window=r['label'],method=label,**r['exploratory_intervals'][label]))
            entry=dict(id=r['id'],window=r['label'],method=label,residual_core_rays=r['residual_core_rays'])
            entry.update({k:v for k,v in geom.items() if not isinstance(v,list)})
            for dec,prefix in [('decoder',''),('residual','residual_')]:
                if dec not in r: continue
                tab=r[dec]['methods'][label]
                entry[prefix+'targets']=r[dec]['n_targets']
                entry[prefix+'sampling_mae']=tab['sampling_mae']
                for zone in ('all','inner','middle','outer'):
                    for val in MEASURES:
                        field=prefix+('' if zone=='all' else zone+'_')+val
                        entry[field]=tab[zone].get(val)
            patches.append(entry)
            for j,(lost,gained) in enumerate(zip(geom['samples_lost_by_depth'],geom['samples_gained_by_depth'])):
                bydepth.append(dict(id=r['id'],window=r['label'],method=label,
                                    depth=j-13.5,lost=lost,gained=gained))
    for typ,group,sub in groups(recs):
        for label in arms:
            row=dict(group=typ,scope=group,method=label,patches=len(sub),meshes=len({r['id'] for r in sub}),
                     total_cells=len(sub)*79**2,core_total_cells=len(sub)*40**2,
                     total_samples=len(sub)*28*80**2)
            g=[r['geometry'][label] for r in sub]
            row.update({k:sum(item[k] for item in g if k in item) for k in TOTALS})
            row.update({k:max((item[k] for item in g if k in item),default=None) for k in MAXIMA})
            row['constraint_violations']=sum(int(item.get('violation',False)) for item in g)
            row['residual_patches']=sum('residual' in rec for rec in sub)
            for dec,prefix in [('decoder',''),('residual','residual_')]:
                for which in MEASURES:
                    row[prefix+which]=mean_by_mesh([(r['id'],r[dec]['methods'][label]['all'].get(which))
                              for r in sub if dec in r])
            groupsummary.append(row)
            extra=[r['exploratory_intervals'][label] for r in sub]
            totals.append(dict(group=typ,scope=group,method=label,**{k:(max if k in ('worst_side_loss','max_side_gain','independent_worst_side_loss','independent_length_error_max') else sum)(v[k] for v in extra) for k in extra[0]}))
            refs=['bicubic'] if label!='candidate' else ['bicubic','v1','gaussian','linear']
            if label=='candidate' and 'exploratory_gaussian' in arms:
                refs.append('exploratory_gaussian')
            for reference in refs:
                if label==reference: continue
                for dec,zone,measure in [('decoder','all','mae'),('decoder','all','variation_mae'),
                                         ('decoder','all','nearest_mae'),('decoder','inner','mae'),
                                         ('decoder','middle','mae'),('decoder','outer','mae'),
                                         ('residual','all','mae')]:
                    scores=paired(sub,label,reference,dec,zone,measure)
                    comparisons.append(dict(group=typ,scope=group,method=label,reference=reference,
                                            target=dec,zone=zone,measure=measure,**scores))
    emit(out/'exploratory_interval_patches.csv',intervals)
    emit(out/'exploratory_interval_summary.csv',totals)
    emit(out/'patches.csv',patches)
    emit(out/'depth_status.csv',bydepth)
    emit(out/'summary.csv',groupsummary)
    emit(out/'paired.csv',comparisons)
    for row in groupsummary:
        if row['scope']=='all':
            print(row['group'],row['method'],*(row[k] for k in ('cells','core_cells','new_triangles','rays_lost','samples_gained','samples_lost','mae','independent_disagreement')))
    for row in comparisons:
        if row['group']=='bend' and row['scope']=='all' and row['measure']=='mae' and row['method']=='candidate' and row['zone']=='all':
            print(row)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    aggregate(read(args.directory),args.output)
