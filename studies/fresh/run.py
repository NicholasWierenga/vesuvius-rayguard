"""Rebuild and check the source-only registered depth-stack comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path,help="New scratch directory outside the sources")
    source=p.add_mutually_exclusive_group()
    source.add_argument("--cache",type=Path,help="Read-only study input cache")
    source.add_argument("--download",action="store_true",help="Request public inputs anonymously")
    source.add_argument("--verify-only",action="store_true",help="Recheck an existing complete first replay")
    source.add_argument("--sources-only",action="store_true",help="Stage and hash source code only")
    p.add_argument("--workers",type=int,choices=(1,2,3),default=1,help="Concurrent checks after all single-thread measurements")
    p.add_argument("--output",default="checks",help="New checks subdirectory")
    args=p.parse_args()
    if not __debug__:
        p.error("Use ordinary Python without -O")
    work=args.work.resolve()
    if work.is_relative_to(HERE) or HERE.is_relative_to(work):
        p.error("Keep the work directory separate from the source directory")
    if not args.verify_only and work.exists():
        p.error("Choose a new scratch directory or use --verify-only")
    if not args.output.isidentifier():
        p.error("Use one simple folder name for the checks")
    result=work/args.output
    if result.exists():
        p.error("Choose a new --output name")
    if not any([args.cache,args.download,args.verify_only,args.sources_only]):
        p.error("Choose --cache, --download, --sources-only or --verify-only")
    env=dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS","BLOSC_NTHREADS"):
        env[k]="1"
    for k in ("PYTHONOPTIMIZE","PYTHONSAFEPATH","PYTHONPATH","BLIND_DOWNLOAD"):
        env.pop(k,None)
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1")
    def call(script,*values,paths=()):
        state=env.copy()
        if paths:
            state["PYTHONPATH"]=os.pathsep.join(str(x) for x in paths)
        print("Running",script,flush=True)
        subprocess.run([sys.executable,"-u","-B",str(HERE/script),*map(str,values)],
                       check=True,env=state,cwd=HERE)

    if not args.verify_only:
        if args.sources_only:
            call("study/replay_study.py",work,"--prepare-only")
            return
        loc=["--cache",str(args.cache.resolve())] if args.cache else ["--download"]
        call("study/replay_study.py",work,*loc,"--decode")
    src=work/"run-1"
    if not (src/"manifest.json").is_file() or not (work/"tables-1"/"ct.csv").is_file():
        p.error("Finish a first decoded study run before using --verify-only")
    from study.listing_audit import validate_listings
    print("Verified historical listings",validate_listings(work),flush=True)
    call("provenance/check_sources.py",work)
    result.mkdir()
    pack=result/"profiles.csv"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[
            pool.submit(call,"audit/replay.py",work,result/"geometry","--run","run-1","--decode"),
            pool.submit(call,"validation/verify.py",work/"fidelity",src,result/"intensity"),
            pool.submit(call,"profiles/packscore.py",src,pack,paths=[work/"active",work/"fidelity"])]
        for job in jobs:
            job.result()
    if hashlib.sha256(pack.read_bytes()).hexdigest()!="6a9126edeb7f470927b101da9101bc0c1fe00d2bec59a1861f9b27cf81e8a516":
        raise ValueError("Whole-profile scores differ. Retain the CSV to inspect the differences.")
    call("profiles/report.py",work,result)
    call("export_profiles.py",work,result/"example")
    print("All comparisons passed. Open",result/"comparison.csv")
    print("Local CT-derived arrays remain under",work)


if __name__=="__main__":
    run()
