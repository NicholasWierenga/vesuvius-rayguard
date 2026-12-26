"""Numerical and timing tables. Use the dictionary only after masked confirmation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

COUNTS = [
    'profiles','total_samples','analytic_cells','analytic_triangles','core_cells',
    'new_analytic_cells','new_analytic_sites','new_analytic_triangles','new_tip_cells',
    'new_tip_sites','new_tip_triangles','new_tip_cells_prior_model_clear','rounded_tip_cells',
    'rounded_tip_failed_rays','above10','signed_intervals_shorter','positive','gained','lost',
    'full','new_full','lost_full','full_spaced','spaced_gained','spaced_lost','accepted',
    'accepted_gained','accepted_lost','inner_accepted','blocks_16','blocks_32',
    'near_pairs','near_rays','gap_violations','newly_near',
]
MAXIMUM=['max_tilt','center_max','max_interval_loss']

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def dump(path,rows):
    with path.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def canonical(path):
    payload=json.dumps(read(path),sort_keys=True,allow_nan=False,separators=(',',':'))+'\n'
    return hashlib.sha256(payload.encode('utf8')).hexdigest()

def summarize(root,out,decode=False):
    out.mkdir(parents=True,exist_ok=True)
    if decode:
        mapping=read(root/'dictionary.json')
    else:
        info=read(root/'handoff.json')
        mapping=dict(arms={code:code for code in info['arms']},
                     windows={r['window']:'sealed-unknown' for r in info['windows']})
    panel=read(root/'handoff.json')
    aggregate=read(root/'anonymous.json')
    panels=[]; latencies=[]; layers=[]; trials=[]; tables={}
    for case in panel['windows']:
        ident=case['window']
        g=read(root/'profiles'/(ident+'.json'))['arms']
        t=read(root/'timings'/(ident+'.json'))['methods']
        metrics=read(root/'scores'/(ident+'.json')) if case['has_ct'] else None
        base=mapping['arms'].get('bicubic','A01')
        ref=statistics.median(v['total_ns'] for v in t[base])
        for name,code in mapping['arms'].items():
            geo=g[code]
            trial=t[code]
            row=dict(**case,stratum=mapping['windows'][ident].split('-')[1],method=name)
            info={k:v for k,v in geo.items() if not isinstance(v,(list,dict))}
            win=dict(row,**info)
            timing=dict(row)
            for field in ('total','geometry','sampling','cpu'):
                x=[r[field+'_ns'] for r in trial if r[field+'_ns'] is not None]
                timing[field+'_ms']=statistics.median(x)/1e6 if x else None
            timing['vs_bicubic']=timing['total_ms']*1e6/ref
            for j,v in enumerate(trial):
                trials.append(dict(row,repeat=j+1,**v))
            for item in geo['per_layer']:
                layers.append(dict(row,**item))
            if metrics:
                score=metrics['arms'][code]
                win.update(targets=metrics['targets'],matched_samples=sum(metrics['matched_per_layer']))
                for mode in ('positive','all','matched'):
                    win[mode+'_covered']=score[mode]['covered']
                    for decoder in ('idw','nearest'):
                        for key,val in score[mode][decoder].items():
                            win[f'{mode}_{decoder}_{key}']=val
                for budget in (50,100):
                    timing[f'meets_{budget}ms']=int(timing['total_ms']<=budget)
                    timing[f'delivered_{budget}ms']=win['positive_idw_within_5']*timing[f'meets_{budget}ms']
            panels.append(win)
            latencies.append(timing)
    geom_summary=[]; ct_summary=[]; speed=[]; paired=[]
    for group in ('bend','control'):
        section=aggregate[group]
        scopes={'all':section['all'],**section['by_mesh']}
        for scope,stats in scopes.items():
            def choose(rows,name):
                return [p for p in rows if p['method']==name and p['group']==group and scope in ('all',p['mesh'])]
            for name,code in mapping['arms'].items():
                sub=choose(panels,name)
                if not sub: continue
                geometry=dict(group=group,scope=scope,method=name,windows=len(sub))
                geometry.update({k:sum(p[k] for p in sub) for k in COUNTS})
                geometry.update({k:max(p[k] for p in sub) for k in MAXIMUM})
                ct_eligible=[item for item in sub if item['has_ct']]
                geometry.update(eligible_ct_windows=len(ct_eligible),
                                sparse_exclusions=len(sub)-len(ct_eligible),
                                geometry_only_full=sum(item['full'] for item in sub if not item['has_ct']),
                                supported_full=sum(item['full'] for item in ct_eligible),
                                supported_full_gained=sum(item['new_full'] for item in ct_eligible),
                                supported_full_lost=sum(item['lost_full'] for item in ct_eligible),
                                supported_accepted=sum(item['accepted'] for item in ct_eligible),
                                supported_accepted_lost=sum(item['accepted_lost'] for item in ct_eligible),
                                supported_accepted_gained=sum(item['accepted_gained'] for item in ct_eligible))
                geom_summary.append(geometry)
                measures=stats['arms'][code]
                ct_sub=[w for w in sub if w['has_ct']]
                assert len(ct_sub)==stats['windows']
                report=dict(group=group,scope=scope,method=name,ct_windows=stats['windows'],
                            targets=stats['targets'],requested_samples=stats['requested_samples'],
                            matched_samples=stats['matched_samples'],positive_samples=measures['positive_samples'],
                            accepted_profiles=sum(w['accepted'] for w in ct_sub),
                            integer_mismatches=sum(w['different_integer_samples'] for w in ct_sub))
                for mode in ('positive','all','matched'):
                    score=measures[mode]
                    report[mode+'_covered']=score['covered']
                    report[mode+'_coverage_pct']=score['coverage_pct']
                    for decoder in ('idw','nearest'):
                        for k,v in score[decoder].items():
                            report[f'{mode}_{decoder}_{k}']=v
                ct_summary.append(report)
                times=[p for p in choose(latencies,name) if p['has_ct']]
                runtime=dict(group=group,scope=scope,method=name,ct_windows=len(times))
                for key in ('total_ms','geometry_ms','sampling_ms','cpu_ms','vs_bicubic'):
                    runtime['median_'+key]=statistics.median(p[key] for p in times)
                for limit in (50,100):
                    for prefix in ('meets','delivered'):
                        col=f'{prefix}_{limit}ms'
                        runtime[col]=sum(p[col] for p in times)
                speed.append(runtime)
                if decode and name not in ('spaced','gaussian_revert','guard_rounded','preserve_rounded'):
                    continue
                for other,reference in mapping['arms'].items():
                    if name==other: continue
                    d=stats['paired'][code][reference]
                    for budget in ('positive','all','matched'):
                        paired.append(dict(group=group,scope=scope,method=name,vs=other,
                                           budget=budget,**d[budget]))
    base_method='bicubic' if decode else 'A01'
    comparison=[]
    for entry in geom_summary:
        original=next(r for r in geom_summary if r['method']==base_method and r['scope']==entry['scope'] and r['group']==entry['group'])
        row={k:entry[k] for k in ('group','scope','method','windows','sparse_exclusions')}
        for k in ('full','full_spaced','accepted','inner_accepted','blocks_16','blocks_32','analytic_cells','rounded_tip_cells','positive','near_pairs','supported_full','supported_accepted'):
            row['delta_'+k]=entry[k]-original[k]
        assert row['delta_full']==entry['new_full']-entry['lost_full']
        assert row['delta_accepted']==entry['accepted_gained']-entry['accepted_lost']
        comparison.append(row)
    dump(out/'vs_native.csv',comparison)
    dump(out/'eligibility.csv',[dict(**r,reason='' if r['has_ct'] else 'sparse source intersects interpolation taps') for r in panel['windows']])
    for name,rows in [('geometry',geom_summary),('ct',ct_summary),('time',speed),('paired',paired),
                      ('patches',panels),('latency',latencies),('repetitions',trials),('layers',layers)]:
        dump(out/(name+'.csv'),rows)
    print('Summaries ready',len(panels),len(trials),len(layers))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--decode',action='store_true',help='Only after the masked confirmation lock')
    args=ap.parse_args()
    summarize(args.root,args.output,args.decode)
