"""Verify whole-profile packing on retained four-mode operator exports."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from rayguard.profiles import extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exports',type=Path)
    ap.add_argument('table',type=Path)
    args=ap.parse_args()
    rows=[]
    for sample in sorted(args.exports.iterdir()):
        if not sample.is_dir() or not (sample/'preserve').is_dir():
            continue
        for method in ['bicubic','linear','guard','preserve']:
            path=sample/method
            with TemporaryDirectory(dir=args.table.parent) as tmp:
                output=Path(tmp)/'pack.npz'
                info=extract(path,output)
                with np.load(output,allow_pickle=False) as packed:
                    x,y,w,h=json.loads(packed['render_metadata'].item())['roi_xywh']
                    iy,ix=packed['canvas_yx'].T-np.array([[y],[x]])
                    assert not packed['rejection_bits'][iy,ix].any()
                    assert np.all(tifffile.imread(path/'status.tif')[:,iy,ix]==3)
                    for k,file in enumerate(sorted((path/'layers').glob('*.tif'))):
                        np.testing.assert_array_equal(tifffile.imread(file)[iy,ix],packed['intensity'][:,k])
                rows.append(dict(window=sample.name,method=method,**info))
    if len(rows)!=100:
        raise ValueError('Expected 25 four-mode exports')
    with args.table.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in ['bicubic','linear','guard','preserve']:
        bends=[r for r in rows if r['method']==method and 'control' not in r['window']]
        print(method,{k:sum(r[k] for r in bends) for k in info})


if __name__=='__main__':
    main()
