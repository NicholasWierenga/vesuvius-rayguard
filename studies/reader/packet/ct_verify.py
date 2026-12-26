"""Audit exact sampled data. Optionally compare every chunk with public S3 metadata."""

import argparse, hashlib, json, time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import requests
from raw import BASE, Raw, EDGE


def get(url, **kwargs):
    for retry in range(5):
        try:
            response = requests.get(url, timeout=(10, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if retry == 4:
                raise
            time.sleep(2**retry)


def listed(volume, z):
    prefix = volume + str(z) + "/"
    args = {"list-type": "2", "prefix": prefix}
    keys = {}
    while True:
        xml = ET.fromstring(get(BASE, params=args).content)
        if xml.findtext("{*}Prefix") != prefix:
            raise ValueError("Wrong bucket prefix")
        for c in xml.findall("{*}Contents"):
            key = c.findtext("{*}Key")
            if not key.startswith(volume):
                raise ValueError(key)
            key = key[len(volume) :].split("/")
            if len(key) == 3 and all(p.isdigit() for p in key):
                keys[tuple(map(int, key))] = (
                    int(c.findtext("{*}Size")),
                    c.findtext("{*}ETag").strip('"'),
                )
        if xml.findtext("{*}IsTruncated") == "false":
            return keys
        token = xml.findtext("{*}NextContinuationToken")
        if not token or args.get("continuation-token") == token:
            raise ValueError("Incomplete S3 enumeration")
        args["continuation-token"] = token


def audit(args):
    cases = json.loads(Path("cases.json").read_text(encoding="utf-8-sig"))
    plan = defaultdict(set)
    for key, cfg in cases.items():
        p = args.cache / (key + "_keys.json")
        plan[cfg["volume"]].update(map(tuple, json.loads(p.read_text())))
    output = {}
    for volume, keys in plan.items():
        store = Raw(dict(volume=volume), args.cache, args.old, args.rays)
        local = json.loads(
            (args.cache / (store.sample + ".json")).read_text(encoding="utf-8-sig")
        )
        if args.online and get(BASE + volume + ".zarray").json() != local:
            raise ValueError("Metadata changed")
        roll = hashlib.sha256(json.dumps(local, sort_keys=True).encode("ascii"))
        sparse = 0
        last_z = None
        for key in sorted(keys):
            z = key[0]
            if args.online and z != last_z:
                objects = listed(volume, z)
                last_z = z
            data = store.available[key].read_bytes()
            if len(data) != EDGE**3:
                raise ValueError(key)
            fill = (store.fills / ("_".join(map(str, key)))).is_file()
            if fill:
                if data != bytes(EDGE**3):
                    raise ValueError("Nonzero absent key")
                sparse += 1
            if args.online:
                need = None if fill else (len(data), hashlib.md5(data).hexdigest())
                if objects.get(key) != need:
                    raise ValueError((volume, key, need, objects.get(key)))
            roll.update(f"{key} {int(fill)} ".encode("ascii"))
            roll.update(hashlib.sha256(data).digest())
        output[volume] = dict(unique=len(keys), fills=sparse, ledger=roll.hexdigest())
        print(volume, output[volume], flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", nargs="+", default=[])
    parser.add_argument("--rays", nargs="+", default=[])
    parser.add_argument("--cache", type=Path, default=Path("ct"))
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--ledger", type=Path, default=Path("ct_ledger.json"))
    args = parser.parse_args()
    result = audit(args)
    if args.ledger.is_file():
        if result != json.loads(args.ledger.read_text()):
            raise ValueError("Unexpected data compared with reference ledger")
    elif args.online:
        args.ledger.write_text(json.dumps(result, indent=2) + "\n")
    else:
        raise FileNotFoundError(args.ledger)
