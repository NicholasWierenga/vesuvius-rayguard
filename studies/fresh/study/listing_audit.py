"""Verify the six historical S3 responses before the third-study replay.

Call validate_listings(work) after input staging. This function never fetches
data or writes files. A changed listing requires a new provenance review.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree as ET


BUCKET = 'vesuvius-challenge-open-data'
ORIGIN = f'https://{BUCKET}.s3.us-east-1.amazonaws.com/'
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
OBJECTS = 'd5ea2b7cc982ac2971dad0fdbce7c64cec722a55768f6c42207d654c2d28efba'


def _request_path(prefix):
    params = urlencode({'list-type':'2', 'prefix':prefix, 'delimiter':'/'})
    digest = sha256((ORIGIN+'?'+params).encode()).hexdigest()
    return 'metadata/'+digest+'.xml'


def _check_xml(raw, prefix, absent, required):
    root = ET.fromstring(raw)
    if root.tag != NS+'ListBucketResult':
        raise ValueError('Expected an S3 ListBucketResult')
    for name,expected in (('Name',BUCKET),('Prefix',prefix),('Delimiter','/'),
                          ('IsTruncated','false')):
        if len(root.findall(NS+name)) != 1 or root.findtext(NS+name) != expected:
            raise ValueError(f'Unexpected listing {name} for {prefix}')
    if any(root.find(NS+tag) is not None for tag in
           ('CommonPrefixes','NextContinuationToken','ContinuationToken','StartAfter')):
        raise ValueError(f'Unexpected nested or partial listing for {prefix}')
    entries = root.findall(NS+'Contents')
    if not entries or root.findtext(NS+'KeyCount') != str(len(entries)):
        raise ValueError(f'Incomplete listing for {prefix}')
    seen = set()
    for entry in entries:
        key = entry.findtext(NS+'Key','')
        if not key.startswith(prefix) or not key[len(prefix):].isdecimal() or key in seen:
            raise ValueError(f'Unexpected or duplicate listed key under {prefix}')
        if key in absent:
            raise ValueError(f'An excluded source object is present: {key}')
        if key in required and entry.findtext(NS+'Size') != str(128**3):
            raise ValueError(f'Incorrect listed size for {key}')
        seen.add(key)
    if not required.issubset(seen):
        raise ValueError(f'Listing omits a selected measured object under {prefix}')
    return len(seen)


def validate_listings(work):
    """Require the exact historical listing receipts and all seven exclusions."""
    work = Path(work)
    raw = (work/'lock'/'objects.json').read_bytes()
    if sha256(raw).hexdigest() != OBJECTS:
        raise ValueError('Unexpected objects.json. Stage the frozen source before this check.')
    catalog = json.loads(raw)
    absent = set(catalog['sparse'])
    groups = defaultdict(set)
    inputs = work/'inputs'
    for key in absent:
        if (inputs/key).exists():
            raise ValueError(f'Unexpected materialized sparse input: {key}')
        groups[key.rsplit('/',1)[0]+'/'].add(key)
    pins = json.loads(Path(__file__).with_name('listing_sha256.json').read_text(encoding='utf-8'))
    if len(absent)!=7 or len(groups)!=6 or set(pins)!={_request_path(k) for k in groups}:
        raise ValueError('Unexpected sparse exclusion or missing listing digest')
    listed = 0
    for prefix,keys in sorted(groups.items()):
        path = _request_path(prefix)
        file = inputs/path
        if not file.is_file():
            raise FileNotFoundError(f'Historical S3 listing missing: {path}')
        if file.stat().st_size > 450_000:
            raise ValueError(f'Oversized S3 listing: {path}')
        data = file.read_bytes()
        if sha256(data).hexdigest() != pins[path]:
            raise ValueError(f'Listing changed for {prefix}. Historical replay cannot be confirmed.')
        measured = {k for k in catalog['ct'] if k.startswith(prefix)}-keys
        listed += _check_xml(data,prefix,keys,measured)
    return dict(listings=len(groups), absent_chunks=len(absent), listed_keys=listed)
