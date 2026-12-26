"""Reproduce the locked second RayGuard study from two local source checkouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SOURCES='2f0282ef40d69e5067da71d368db2485ed39fe141fc6949f95ebd795ca07a573'
SELECTION='20dba4a2fba87f77c8c0a459e2589e4b0adea8daaa398d620c2971eaf61513b9'
OBJECTS='e1caa8f3ced5131e5ec9c55ca3a1dc1a0ce2d141b208ca87ee105d5b5c3eac6c'
SOLVER='af44035c940571e9e7b127e0eda3b46a31062d083cbe1d4e9f37c72071595a62'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def recorded(raw,digest,lines):
    # A Git checkout may normalize CRLF and strip a final blank line.
    # Only accept the exact frozen bytes after reversing those changes.
    if sha(raw)==digest:
        return raw
    normalized=raw.replace(b'\r\n',b'\n')
    mask=set(lines or ())
    for candidate in (normalized, normalized+b'\n'):
        pieces=candidate.split(b'\n')
        restored=b'\n'.join(line+(b'\r' if i in mask else b'') for i,line in enumerate(pieces))
        if sha(restored)==digest:
            return restored
    return raw


def copy_exact(src,dest,digest,lines=None):
    raw=recorded(src.read_bytes(),digest,lines)
    if sha(raw)!=digest:
        raise ValueError(f'File differs from study source: {src}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(raw)

def setup(base,v1,v2):
    if base.exists() and not (base/'rayguard-replay-work').is_file():
        raise FileExistsError('Choose a new output folder')
    base.mkdir(parents=True,exist_ok=True)
    (base/'rayguard-replay-work').write_text('RayGuard v2 evaluation\n')
    for name in ('inputs','private','tools','lock'):
        (base/name).mkdir(exist_ok=True)
    endings=json.loads((HERE/'line_endings.json').read_text())
    def pinned(source,destination,expected):
        copy_exact(source,base/destination,expected,endings.get(destination,[]))
    for name,h in [('sources.json',SOURCES),('selection.json',SELECTION),('objects.json',OBJECTS),('solver.json',SOLVER)]:
        pinned(HERE/'lock'/name,'lock/'+name,h)
    sources=json.loads((base/'lock'/'sources.json').read_text())
    chosen=json.loads((base/'lock'/'selection.json').read_text())
    pinned(HERE/'lock'/'protocol.md','lock/protocol.md',sources['protocol'])
    for key,h in sources['v1'].items():
        pinned(v1/key,'frozen/'+key,h)
    solver=json.loads((base/'lock'/'solver.json').read_text())
    for key,h in solver.items():
        pinned(v2/'rayguard'/key,'isolated/rayguard/'+key,h)
    for key in ('__init__.py','build.py'):
        shutil.copyfile(v2/'rayguard'/key,base/'isolated'/'rayguard'/key)
    for path in (HERE/'tools').glob('*.py'):
        if path.name!='choose.py':
            shutil.copyfile(path,base/'tools'/path.name)
    pinned(HERE/'tools'/'choose.py','tools/choose.py',chosen['script'])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('v1',type=Path,help='Local checkout of original v1 at 9cfd93d')
    ap.add_argument('v2',type=Path,help='Local checkout of the frozen v2 source')
    ap.add_argument('work',type=Path,help='Separate workspace, including a partial CT cache')
    ap.add_argument('--download',action='store_true',help='Allow anonymous downloads of the listed public inputs')
    ap.add_argument('--select',action='store_true',help='Also repeat the geometry-only patch search')
    ap.add_argument('--prepare-only',action='store_true',help='Only prepare and verify source trees')
    opts=ap.parse_args()
    work=opts.work.resolve()
    setup(work,opts.v1,opts.v2)
    if opts.prepare_only: return
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join(str(work/k) for k in ('tools','frozen','.'))
    env.pop('BLIND_DOWNLOAD',None)
    def run(*args,cwd=work,download=False):
        options=env.copy()
        if download and opts.download:
            options['BLIND_DOWNLOAD']='1'
        subprocess.run([sys.executable,*args],env=options,cwd=cwd,check=True)
    for name in ('frozen','isolated'):
        run('-m','rayguard.build',cwd=work/name)
    run('tools/audit_smoke.py')
    run('tools/pinned.py',download=True)
    if opts.select:
        run('tools/verify_selection.py')
    run('tools/stage.py',SELECTION,download=True)
    index=1
    while (work/f'run-{index}').exists():
        index+=1
    run('tools/replay.py','adapter',f'run-{index}',OBJECTS,'--exploratory','adapter.matched')
    run('tools/report.py',f'run-{index}',f'tables-{index}')
    expected=json.loads((HERE/'reference.json').read_text())
    for folder,items in [(work/f'run-{index}',expected['records']), (work/f'tables-{index}',expected['tables'])]:
        unmatched=[name for name,h in items.items() if sha((folder/name).read_bytes().replace(b'\r\n',b'\n'))!=h]
        if unmatched:
            print('Numerical or formatting differences with reference in',folder,unmatched)
        else:
            print('Reference matched',len(items),'files in',folder)
    print('Tables in',work/f'tables-{index}')

if __name__=='__main__':
    main()
