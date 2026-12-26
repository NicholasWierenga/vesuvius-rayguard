"""Regenerate registered structural CT figures in an external workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from ..data import fetch
from .metrics import metrics
from .surface import materialize

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "regions.json").read_text())
PINS = json.loads((ROOT / "objects.json").read_text())


def get_inputs(case, cache, download):
    row = case["source"]
    keys = [row["mesh"] + name for name in row["objects"]]
    keys.extend([row["volume"] + ".zarray", *case["keys"]])
    for key in keys:
        pin = PINS[key]
        path = cache / key
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"{key} missing. Pass --download to enable public AWS access.")
            time.sleep(.35)
            path = fetch(cache, key, pin["bytes"])
        if (path.stat().st_size != pin["bytes"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]):
            raise ValueError(f"Reference object differs: {key}")


def draw(name, scratch, cache, output):
    from .plate import display

    measures = metrics(scratch / "cache" / name)
    result = display(name, CASES, cache, scratch)
    for method, stats in measures.items():
        result["methods"][method].update(stats)
    target = output / (name + ".json")
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(scratch / (name + ".png"), output / (name + ".png"))
    reference = ROOT / "figures" / target.name
    if reference.exists():
        print(name, "numeric reference matched" if json.loads(reference.read_text()) == result
              else "numeric differences from reference, inspect sidecar", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path, help="External workspace, including partial CT cache")
    args.add_argument("--case", choices=CASES, help="Default is all three plates")
    args.add_argument("--download", action="store_true", help="Permit anonymous AWS downloads")
    opts = args.parse_args()
    work = opts.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))
    cache = work / "inputs"
    output = work / "figures"
    output.mkdir(exist_ok=True)
    for name in ([opts.case] if opts.case else ["1447_75", "1447_max", "0139_max"]):
        case = CASES[name]
        get_inputs(case, cache, opts.download)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            scratch = Path(tmp)
            materialize(cache, case, scratch / "cache" / name)
            draw(name, scratch, cache, output)
    print("Figures and numerical sidecars in", output)


if __name__ == "__main__":
    main()
