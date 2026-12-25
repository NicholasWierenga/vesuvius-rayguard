"""Build compact tables from benchmark outputs without shipping any scan data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import SOURCES


def write(out, rows):
    with out.open('w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('destination', type=Path)
    args = ap.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    rows, parity, whole = [], [], []
    for k, source in SOURCES.items():
        selected = json.loads((args.cache/(k+'.json')).read_text())
        for j, patch in enumerate(selected['patches']):
            rec = json.loads((args.cache/f'{k}-{j}.json').read_text())
            assert rec['box'] == patch['box']
            methods = rec['decoder']['methods']
            for m, a in methods.items():
                gain = {}
                for group in ('inner', 'middle', 'outer', 'all'):
                    gain[group+'_gain_pct'] = 100*(1-a[group]['mae']/methods['bicubic'][group]['mae'])
                field = dict(mesh=k, split=source['split'], patch=j, group=patch['group'],
                             x=patch['box'][0], y=patch['box'][1], method=m)
                rows.append(dict(**field, **rec['geometry'][m], **a['all'], **gain,
                                 sampling_mae=a['sampling_mae'], sampling_max_error=a['sampling_max_error']))
                if m in rec['native']:
                    parity.append(dict(**field, **rec['native'][m]))
        if source['split'] == 'test':
            info = json.loads((args.cache/f'whole-{k}.json').read_text())
            assert info['bicubic']['pixels'] == selected['valid']
            assert info['bicubic']['fold_cells'] == selected['affected_cells']
            for name, entry in info.items():
                whole.append(dict(mesh=k, method=name, **{
                    field: entry.get(field, 0 if field != 'unchanged' else entry['pixels'])
                    for field in ('pixels','fold_cells','new_cells','new_triangle_sites','degrees_max',
                                  'degrees_sum','above10','unchanged','shift_max','shift_sum')}))
    write(args.destination/'patches.csv', rows)
    write(args.destination/'whole.csv', whole)
    if parity:
        write(args.destination/'native.csv', parity)
    summaries = []
    for split in ('dev','test'):
        for group in ('bend','control'):
            for method in methods:
                rr = [r for r in rows if r['split']==split and r['group']==group and r['method']==method]
                def mean(field):
                    return round(float(np.mean([r[field] for r in rr])), 6)
                def total(field):
                    return sum(r[field] for r in rr)
                summary = dict(split=split, group=group, method=method, patches=len(rr),
                               wins=sum(r['all_gain_pct']>0 for r in rr),
                               ties=sum(r['all_gain_pct']==0 for r in rr),
                               **{k:total(k) for k in ('n','cells','core_cells','new_cells',
                                    'new_triangle_sites','rays_at_risk','close','close_and_similar','peak_jump','above10')},
                               **{k:mean(k) for k in ('mae','rmse','nearest_mae','variation_mae','target_fraction_hit',
                                       'inner_gain_pct','middle_gain_pct','outer_gain_pct','all_gain_pct')})
                summaries.append(summary)
                print(split,group,method,summary['cells'],summary['all_gain_pct'],flush=True)
    write(args.destination/'summary.csv', summaries)


if __name__ == '__main__':
    main()
