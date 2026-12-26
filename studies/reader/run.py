"""Build and run the paired RayGuard study in an isolated work folder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "87d7fd9214cfc2f396fa0edd2a9102c53b5ae137"
CHECKPOINT = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
ROSTER = ("w058", "w060", "ag896", "ag405", "w00", "0009B", "0500P2")
ARMS = ("bicubic", "guard", "linear", "gauss10", "rollback")


def digest(file):
    with file.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def run(*args):
    cmd = [sys.executable, "-B", "-u", *map(str, args)]
    print("Running", *cmd[3:], flush=True)
    subprocess.run(cmd, check=True)


def setup(args):
    root = args.work.resolve()
    if root.is_relative_to(HERE) or root.is_relative_to(args.rayguard.resolve()):
        raise ValueError("Use a private scratch directory outside both checkouts")
    if root.exists():
        raise FileExistsError(f"Need a fresh directory: {root}")
    if args.full:
        if not args.fetch:
            raise ValueError("--full requires explicit --fetch")
        if args.weights is None or digest(args.weights) != CHECKPOINT:
            raise ValueError("Supply the pinned Reader v3 weights")
        args.weights = args.weights.resolve()
    raw = {}
    for module, pin in json.loads((HERE / "source_pins.json").read_text()).items():
        data = subprocess.check_output(
            [
                "git",
                "-C",
                str(args.rayguard.resolve()),
                "cat-file",
                "blob",
                f"{REV}:rayguard/{module}",
            ]
        )
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("Unverified RayGuard source")
        raw[module] = data
    root.parent.mkdir(exist_ok=True, parents=True)
    if args.full:
        run(HERE / "eligibility/inputs.py", "--restore", root)
    else:
        root.mkdir()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    for k in ("PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"):
        os.environ[k] = "1"
    for k in ("TMPDIR", "TMP", "TEMP", "TORCH_HOME", "CUDA_CACHE_PATH"):
        folder = root / "runtime" / k
        folder.mkdir(exist_ok=True, parents=True)
        os.environ[k] = str(folder)
    for src in HERE.rglob("*"):
        if not src.is_file() or (
            src.suffix not in {".py", ".cpp", ".json", ".md"} and src.name != "LICENSE"
        ):
            continue
        if "__pycache__" in src.parts or ".git" in src.parts:
            continue
        path = root / src.relative_to(HERE)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            raise FileExistsError(path)
        shutil.copyfile(src, path)
    os.chdir(root)
    path = root / "source/rayguard"
    path.mkdir(parents=True)
    for name, data in raw.items():
        (path / name).write_bytes(data)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        str(root / n) for n in ("source", "numerics")
    )
    os.environ["PHERC0841_ROOT"] = str(root / "eligibility/0841")
    os.environ["RAYGUARD_AUDIT_ROOT"] = str(root / "audit")
    run("-m", "rayguard.build")
    flags = (
        ["-static", "-static-libgcc", "-static-libstdc++"]
        if os.name == "nt"
        else ["-fPIC"]
    )
    flags += ["-dynamiclib" if sys.platform == "darwin" else "-shared"]
    lib = "sample_u8.dll" if os.name == "nt" else "sample_u8.so"
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            *flags,
            "numerics/sample_u8.cpp",
            "-o",
            "numerics/" + lib,
        ],
        check=True,
    )
    run("test_reader_flags.py")
    run("numerics/test_sample_u8.py")
    run("stats/test_paired.py")
    run("stats/check_tables.py")
    run("gpu/test_paired.py")
    run("gpu/test_polarity.py")
    run("audit/sparse.py", "--self-test")
    if not args.full:
        return
    run("eligibility/inputs.py", "--check")
    run("audit/hf_source.py", "data")
    Path("ct").mkdir()
    for name, metadata in json.loads(Path("headers.json").read_text()).items():
        (Path("ct") / name).write_text(json.dumps(metadata, indent=2))
    run("packet/raw.py", "cases.json", *ROSTER, "--fetch", "--workers", args.workers)
    run("packet/ct_verify.py")
    run("packet/geometry.py", "cases.json", "geom")
    run("packet/ray_warnings.py")
    run("audit/sparse.py", "0009B", "0500P2")
    run("packet/sample_stacks.py", "cases.json", *ROSTER)
    run("numerics/offline_gate.py", *ROSTER)
    run("eligibility/hf_order.py")
    run("eligibility/check_polarity.py", "stacks")
    run("audit/sparse.py", "--polarity", "0009B", "0500P2")
    run("packet/polarity_warnings.py", "--case", *ROSTER[2:])
    run("check_flags.py")
    run(
        "gpu/paired_reader.py",
        "--case",
        *ROSTER,
        "--arms",
        *ARMS,
        "--stacks",
        "stacks",
        "--output",
        "maps",
        "--reader-root",
        "reader",
        "--weights",
        args.weights,
        "--run",
    )
    run(
        "gpu/audit_receipts.py",
        "cases.json",
        "stacks",
        "maps",
        "reports/receipts.json",
        "--verify",
    )
    run("packet/evaluate.py", "--verify")
    run("stats/check_primary.py")
    run("recall_check.py")
    run(
        "gpu/polarity_reader.py",
        "--case",
        *ROSTER[2:],
        "--boxes",
        "cases.json",
        "--stacks",
        "stacks",
        "--original",
        "maps",
        "--output",
        "maps_polarity",
        "--reader-root",
        "reader",
        "--weights",
        args.weights,
        "--run",
    )
    run(
        "gpu/audit_receipts.py",
        "cases.json",
        "stacks",
        "maps_polarity",
        "reports_polarity/receipts.json",
        "--verify",
        "--original",
        "maps",
        "--reversed-cases",
        *ROSTER[2:],
    )
    run("packet/evaluate.py", "--polarity", "--verify")
    run("tables.py")
    print("Private numerical results:", root / "reports")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rayguard", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--full", action="store_true")
    setup(p.parse_args())
