"""Anonymous, bounded, atomic cache for the listed public source objects."""
import hashlib
import json
import time
from pathlib import Path

import requests

PINS = json.loads((Path(__file__).parent / 'objects.json').read_text())
BASE = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
SOURCES = json.loads((Path(__file__).resolve().parents[1] / 'sources.json').read_text())


def fetch(cache, key, limit=16000000):
    path = Path(cache) / key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix('.part')
        for attempt in range(4):
            try:
                with requests.get(BASE + key, timeout=(10, 45), stream=True) as r:
                    r.raise_for_status()
                    with partial.open('wb') as f:
                        for chunk in r.iter_content(262144):
                            f.write(chunk)
                            if f.tell() > limit:
                                raise ValueError(f'{key} exceeds {limit} bytes')
                    if 'Content-Length' in r.headers and int(r.headers['Content-Length']) != partial.stat().st_size:
                        raise IOError('Incomplete object')
                    etag = r.headers.get('ETag', '').strip('"')
                    if len(etag) == 32 and hashlib.md5(partial.read_bytes()).hexdigest() != etag:
                        raise IOError('Mismatched ETag')
                    partial.replace(path)
                    break
            except (requests.RequestException, IOError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    if key in PINS and hashlib.sha256(path.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError(f'Benchmark object does not match frozen SHA-256: {key}')
    return path


def mesh(cache, sample):
    key = SOURCES[sample]['mesh']
    for name in ['x.tif', 'y.tif', 'z.tif', 'meta.json']:
        path = fetch(cache, key + name)
    return path.parent
