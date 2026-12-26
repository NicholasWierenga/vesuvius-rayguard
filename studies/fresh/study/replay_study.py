"""Rebuild the frozen randomized RayGuard study outside this source tree.

The input study bundle includes all original method and scorer sources. Only
the listed public CT and mesh objects must come from a cache or public AWS.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
TREATMENTS = "9c853450d0329243a7cb839fdca3728e4722a27abb60d4eb8a5e36c6a7322d56"
ORIGIN = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_locked(source, target, expected, layout):
    """Reconstitute recorded CRLF locations only. Then verify original hashes."""
    raw = source.read_bytes()
    if digest(raw) != expected:
        parts = raw.replace(b"\r\n", b"\n").split(b"\n")
        marked = set(range(len(parts)-1)) if layout == "all" else set(layout or ())
        raw = b"\n".join(part + (b"\r" if n in marked else b"")
                         for n, part in enumerate(parts))
    if digest(raw) != expected:
        raise ValueError(f"Source differs from the locked run: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)


def prepare(work):
    for forbidden in (HERE,):
        if work == forbidden or work.is_relative_to(forbidden):
            raise ValueError("Use a separate output directory outside the study")
    marker = work / "rayguard-third-study"
    if work.exists() and not marker.is_file():
        raise FileExistsError("Choose a new evaluation directory")
    work.mkdir(parents=True, exist_ok=True)
    marker.write_text("RayGuard third evaluation\n", encoding="utf-8")
    for subdir in ("inputs", "private", "lock", "tools"):
        (work/subdir).mkdir(exist_ok=True)

    formatting = load(HERE/"line_endings.json")
    def put(source, key, expected):
        if not (work/key).resolve().is_relative_to(work):
            raise ValueError("Unexpected destination")
        copy_locked(source, work/key, expected, formatting.get(key))

    locks = load(HERE/"reference.json")["locks"]
    if locks["treatments.json"] != TREATMENTS:
        raise ValueError("Unexpected source registration")
    for name, expected in locks.items():
        if name != "selection.json":
            put(HERE/"lock"/name, "lock/"+name, expected)
    aliases = load(HERE/"shared_sources.json")
    def original(key):
        src = (HERE/"frozen"/aliases.get(key,key)).resolve()
        if not src.is_relative_to((HERE/"frozen").resolve()):
            raise ValueError("Invalid source path")
        return src

    cohort = load(work/"lock"/"cohort.json")
    for name, expected in cohort["selector_sources"].items():
        put(original("baseline/rayguard/"+name), "baseline/rayguard/"+name, expected)
    (work/"baseline"/"rayguard"/"__init__.py").touch()
    treatment = load(work/"lock"/"treatments.json")
    for key, expected in treatment["source_pins"].items():
        put(original(key), key, expected)
    shutil.copyfile(original("tools/summarize.py"), work/"tools"/"summarize.py")


def seed_cache(work, source):
    """Copy exact, selected files only. Never import the old request ledger."""
    obj = load(work/"lock"/"objects.json")
    previous = load(work/"private"/"fetches.json") if (work/"private"/"fetches.json").exists() else {}
    expected = load(HERE/"public_mesh_pins.json")
    expected.update({k:h for k,h in obj["ct"].items() if k not in obj["sparse"]})
    def add(key, rel, pin):
        src = source/rel
        dest = work/"inputs"/rel
        if not src.is_file() or dest.is_file():
            return
        if not src.resolve().is_relative_to(source) or not dest.resolve().is_relative_to(work/"inputs"):
            raise ValueError("Unexpected source or destination")
        data = src.read_bytes()
        if pin and digest(data) != pin:
            raise ValueError(f"Cached input differs: {src}")
        previous[key] = dict(sha256=digest(data), bytes=len(data),
                             etag=hashlib.md5(data,usedforsecurity=False).hexdigest())
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    for key, value in expected.items():
        add(key, key, value)
    for key in obj["sparse"]:
        prefix = key.rsplit("/",1)[0]+"/"
        query = "?"+urlencode({"list-type":"2","prefix":prefix,"delimiter":"/"})
        rel = "metadata/"+digest((ORIGIN+query).encode())+".xml"
        add(query, rel, None)
    (work/"private"/"fetches.json").write_text(json.dumps(previous), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("--cache",type=Path,help="Existing verified input cache, including public sparse listings")
    ap.add_argument("--download",action="store_true",help="Allow public AWS input retrieval")
    ap.add_argument("--select",action="store_true",help="Repeat the full deterministic geometry selector")
    ap.add_argument("--prepare-only",action="store_true",help="Check all source pins without compilation")
    ap.add_argument("--stage-only",action="store_true",help="Stop after input checks and sparse-contact audit")
    ap.add_argument("--decode",action="store_true",help="Request named tables after the confirmation lock")
    opts = ap.parse_args()
    work = opts.work.resolve()
    prepare(work)
    if opts.prepare_only:
        print("All source pins verified")
        return
    if opts.cache:
        seed_cache(work,opts.cache.resolve())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.pop("BLIND_DOWNLOAD",None)
    env.pop("PYTHONOPTIMIZE",None)
    def run(*args, code="active", network=False, cwd=work):
        state=env.copy()
        state["PYTHONPATH"]=os.pathsep.join(str(work/folder) for folder in (code,"tools","."))
        if network and opts.download:
            state["BLIND_DOWNLOAD"]="1"
        subprocess.run([sys.executable,"-u",*args],cwd=cwd,env=state,check=True)

    run("-m","rayguard.build",code="baseline",cwd=work/"baseline")
    selection = work/"lock"/"selection.json"
    expected = load(HERE/"reference.json")["locks"]["selection.json"]
    if opts.select or not selection.exists():
        run("tools/select_random.py",code="baseline",network=True)
    # On POSIX, recover the original CRLF encoding of the generated JSON.
    copy_locked(selection, selection, expected, "all")
    print("Geometry selection verified", expected, flush=True)
    run("tools/stage.py",code="baseline",network=True)
    run("tools/sparse.py",code="baseline")
    from listing_audit import validate_listings
    print("Verified listing evidence",validate_listings(work),flush=True)
    if opts.stage_only:
        return
    run("-m","rayguard.build",cwd=work/"active")
    run("-c","import rayguard.guard; from rounded_solver import gate; gate.build()")
    number=1
    while (work/f"run-{number}").exists():
        number+=1
    folder=f"run-{number}"
    run("tools/replay.py",folder)
    run("tools/summarize.py",folder,f"tables-{number}",*(["--decode"] if opts.decode else []))
    raw = load(work/folder/"anonymous.json")
    canonical = (json.dumps(raw,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode("utf-8")
    print("Canonical CT digest",digest(canonical))
    same = digest(canonical)==load(HERE/"reference.json")["aggregate"]
    print("Reference matched", same)
    if not same:
        raise SystemExit("Inspect the numerical differences in the new output")

if __name__=="__main__":
    main()
