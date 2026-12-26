"""Locked geometry, profile, timing and CT replay. All reads are local."""
import argparse
import json
import os
import sys
import time
import platform
from pathlib import Path
import numpy as np
from pins import ROOT, LOCK, CACHE, REG, sha, write
from sealed import cases, extract
from service import T,preload,repeated
from measure import evaluate
from rayguard.grid import Grid
from fidelity import score, aggregate

def file_digest(path):
    return sha(path.read_bytes())

def fixture(path,arrays):
    np.savez(path,**arrays)
    return file_digest(path)

def blind_names(extras):
    names=REG['mandatory']+list(extras)
    assert names[0]=='bicubic' and len(set(names))==len(names)
    order=np.random.Generator(np.random.PCG64([20261226,5])).permutation(names[1:])
    return {name:f'A{index+1:02}' for index,name in enumerate(['bicubic']+order.tolist())}

def run(output,settings):
    if os.environ.get('BLIND_DOWNLOAD')=='1':
        raise RuntimeError('Offline replay only')
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a workspace output subdirectory')
    if output.exists():
        raise FileExistsError('Choose a new replay folder')
    init=json.loads(settings.read_text())
    for rel,expected in init['source_pins'].items():
        if file_digest(ROOT/rel)!=expected:
            raise ValueError(f'Frozen source differs: {rel}')
    extra=preload(init['extra'])
    assignments=blind_names(extra)
    ids=sorted(assignments.values())
    jobs=list(cases())
    order=np.random.Generator(np.random.PCG64([20261226,6])).permutation(len(jobs))
    windows=[]
    keymap={}
    for j,i in enumerate(order):
        ident,row,label,patch,hashes=jobs[i]
        key=f'W{j+1:02}'
        windows.append(dict(mesh=row['alias'],window=key,
                            group='control' if label=='control' else 'bend',
                            has_ct=hashes is not None))
        keymap[key]=ident
    for folder in ('geometry','ct','scores','profiles','timings'):
        (output/folder).mkdir(parents=True)
    write(output/'dictionary.json',dict(arms=assignments,windows=keymap))
    write(output/'handoff.json',dict(arms=ids,windows=windows))
    report=dict(settings=file_digest(settings),handoff=file_digest(output/'handoff.json'),
                fixtures={},scores={},profiles={})
    records=[]
    for j,i in enumerate(order):
        ident,row,label,patch,hashes=jobs[i]
        route=windows[j]
        key=route['window']
        grid=Grid.read(CACHE/row['mesh'])
        vol,o=extract(patch,hashes)
        bounds=(np.zeros(3),np.array(row['zarray']['shape'][::-1])-1)
        t0=time.perf_counter()
        methods,times=repeated(list(assignments),grid,patch['box'],bounds,extra,vol,o,j)
        base=methods['bicubic']
        if np.count_nonzero(base['flags'][32:96,32:96])!=patch['fail64']:
            raise RuntimeError('Bicubic reference drift')
        directions=dict(native=base['p'],offsets=T,valid=base['v'],lo_xyz=bounds[0].astype(int),hi_xyz=bounds[1].astype(int))
        ct_fixture=dict(native=base['p'],offsets=T,ct=vol,origin=o)
        labels={}
        geometry={}
        timing={}
        original=None
        for name,arm_id in assignments.items():
            item=methods[name]
            for field in ('p','d'):
                directions[arm_id+'_'+field]=item[field]
            if vol is not None:
                for field in ('p','d','stack','status'):
                    ct_fixture[arm_id+'_'+field]=item[field]
                labels[arm_id]=(item['p'],item['d'],item['stack'],item['status'])
            metrics,incident=evaluate(name,item,base,vol,o,original)
            if original is None: original=incident
            geometry[arm_id]=metrics
            timing[arm_id]=times[name]
        gkey='geometry/'+key+'.npz'
        report['fixtures'][gkey]=fixture(output/gkey,directions)
        gj=output/'profiles'/(key+'.json')
        write(gj,dict(**route,arms=geometry))
        report['profiles'][key]=file_digest(gj)
        score_s=None
        if vol is not None:
            ckey='ct/'+key+'.npz'
            report['fixtures'][ckey]=fixture(output/ckey,ct_fixture)
            start_score=time.perf_counter()
            entry=score.evaluate(vol,o,base['p'],T,labels)
            score_s=time.perf_counter()-start_score
            entry.update(mesh=route['mesh'],window=key,group=route['group'])
            records.append(entry)
            sj=output/'scores'/(key+'.json')
            write(sj,entry)
            report['scores'][key]=file_digest(sj)
        seconds=time.perf_counter()-t0
        write(output/'timings'/(key+'.json'),dict(**route,methods=timing,
              elapsed_seconds=seconds,decoder_seconds=score_s))
        print(key,'complete',round(seconds,3),flush=True)
        del methods,ct_fixture,vol,labels,directions
    result=aggregate.aggregate(records)
    write(output/'anonymous.json',result)
    report['anonymous']=file_digest(output/'anonymous.json')
    write(output/'manifest.json',report)
    print('Complete',file_digest(output/'manifest.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--settings',type=Path,default=LOCK/'treatments.json')
    opts=ap.parse_args()
    run(opts.output,opts.settings)
