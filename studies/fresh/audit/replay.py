"""Recheck the frozen anonymous layer paths using a completed study workspace."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MANIFEST = '585523ec3c4ad468490df6a9774bc7f420f8950eff6cb431bbbe4232098b44a7'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require_digest(data, expected, name):
    actual = sha(data)
    if actual != expected:
        raise ValueError(f'Unexpected SHA-256 for {name}. Expected {expected}, got {actual}')
    return data


def reference():
    data = (HERE/'reference.json').read_bytes().replace(b'\r\n', b'\n')
    return json.loads(require_digest(data, MANIFEST, 'reference.json'))


def registered_json(path, digest):
    # The original writer used Windows newlines. Never rewrite a workspace file.
    raw = path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    return json.loads(require_digest(raw, digest, path.name))


def stage(destination, pins):
    """Reconstruct exactly the bytes recorded by the original reviewer."""
    for key, spec in pins['checker'].items():
        lines = (HERE/key).read_bytes().replace(b'\r\n', b'\n').split(b'\n')
        layout = spec['crlf']
        endings = range(len(lines)-1) if layout == 'all' else set(layout)
        raw = b'\n'.join(s + (b'\r' if i in endings else b'') for i, s in enumerate(lines))
        require_digest(raw, spec['sha256'], key)
        target = destination/key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def check_workspace(work, run, pins):
    lock = work/'lock'/'treatments.json'
    source = json.loads(require_digest(lock.read_bytes(), pins['treatments'], lock.name))
    for rel, digest in source['source_pins'].items():
        if rel.startswith('active/rayguard/'):
            require_digest((work/rel).read_bytes(), digest, rel)
    library = work/'active'/'rayguard'/('prisms.dll' if os.name == 'nt' else 'kernel.so')
    if not library.is_file():
        raise FileNotFoundError(f'The study must build its active package first. Missing {library}')
    handoff = run/'handoff.json'
    config = registered_json(handoff, pins['handoff'])
    if len(config['arms']) != 14 or len(config['windows']) != 16:
        raise ValueError('Expected the registered 16 windows and 14 fields per window')
    for label, expected in pins['geometry'].items():
        require_digest((run/'geometry'/(label+'.npz')).read_bytes(), expected, label)
    print('Active sources, handoff and all 16 geometry pins match', flush=True)


def run_checker(active, handoff, out, pins):
    """Use the prebuilt study package and build only the independent sign checker."""
    env = dict(os.environ, PYTHONPATH=str(active.resolve()), PYTHONDONTWRITEBYTECODE='1')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    for key in ('PYTHONOPTIMIZE', 'BLIND_DOWNLOAD', 'PYTHONSAFEPATH'):
        env.pop(key, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='audit-src-') as tmp:
        stage(Path(tmp), pins)
        subprocess.run([sys.executable, '-B', '-u', 'blind_gate.py',
                        str(handoff.resolve()), str(out.resolve())],
                       env=env, cwd=tmp, check=True)


def verify_csv(folder, expected):
    for name, digest in expected.items():
        raw = (folder/name).read_bytes().replace(b'\r\n', b'\n')
        require_digest(raw, digest, name)
        print('Verified', name, digest, flush=True)


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def decode(scores, dictionary, destination, pins):
    # Freeze both anonymous files before opening the key.
    verify_csv(scores, pins['anonymous'])
    labels = registered_json(dictionary, pins['dictionary'])
    names = {v:k for k,v in labels['arms'].items()}
    grouped = []
    for row in read(scores/'summary.csv'):
        if row['group'] == 'control':
            if row['has_ct'] != 'all':
                continue
            scope = 'controls'
        else:
            scope = {'all':'all_bends','1':'ct_bends','0':'geometry_only_bends'}[row['has_ct']]
        grouped.append(dict(scope=scope, solver=names[row['method']], **row))
    windows = [dict(window=labels['windows'][r['roi']], solver=names[r['method']], **r)
               for r in read(scores/'all.csv')]
    destination.mkdir(exist_ok=False, parents=True)
    write(destination/'comparison.csv', grouped)
    write(destination/'windows.csv', windows)
    verify_csv(destination, pins['decoded'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path, help='Completed replay_study.py workspace')
    ap.add_argument('out', type=Path, help='New directory for this independent audit')
    ap.add_argument('--run', default='run-1', help='Numbered run folder in the workspace')
    ap.add_argument('--decode', action='store_true', help='Verify and decode after both anonymous files match')
    args = ap.parse_args()
    if not re.fullmatch(r'run-[1-9][0-9]*', args.run):
        ap.error('Use a numbered folder such as run-1')
    work = args.work.resolve()
    run = work/args.run
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(p) for p in (HERE, run, work/'active')):
        ap.error('Use a new output folder outside the sources and scored inputs')
    pins = reference()
    check_workspace(work, run, pins)
    run_checker(work/'active', run/'handoff.json', out, pins)
    stamps = json.loads((out/'sha256.json').read_text(encoding='utf-8'))
    if any(stamps[k] != v for k, v in pins['geometry'].items()):
        raise ValueError('A geometry fixture changed during the audit')
    if args.decode:
        decode(out, run/'dictionary.json', out/'decoded', pins)
    else:
        verify_csv(out, pins['anonymous'])


if __name__ == '__main__':
    main()
