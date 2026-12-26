"""Exact full-extent Reader v3 inference on aligned 28-plane stack groups.

The default command validates input headers and prints the schedule on CPU.
Only --run imports the frozen reader or initializes CUDA. No labels are accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

TILE = 384
STEP = 192
BATCH = 4
VIEWS = (0, 1, 2, 3)
SOURCE = {
    "reader": "dabc80451661c35a0d8a748f7511bd231781ac2426e8a4885a6f06f4326dc97d",
    "infer": "6a99b00e70fc438ea428c1ac8f91c2b83420ada9b2aff4c632d9cde2865fbc48",
}
WEIGHT_SHA = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def starts(length):
    if length < TILE:
        raise ValueError("Each panel dimension must be at least 384")
    k = list(range(0, length - TILE + 1, STEP))
    if k[-1] != length - TILE:
        k.append(length - TILE)
    return k


def layout(h, w):
    y, x = starts(h), starts(w)
    n = len(y) * len(x)
    return {
        "height": h,
        "width": w,
        "positions_per_view": n,
        "batches_per_view": (n + BATCH - 1) // BATCH,
        "last_batch": n % BATCH or BATCH,
        "y_starts": y,
        "x_starts": x,
        "raw_view_bytes": 16 * h * w,
        "input_bytes": 28 * h * w,
    }


def identifier(s):
    if not isinstance(s, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,78}", s
    ):
        raise ValueError("Use a short portable panel or arm identifier")
    return s


def stack(path):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        not isinstance(a, np.ndarray)
        or a.ndim != 3
        or a.shape[0] != 28
        or a.dtype != np.uint8
    ):
        raise ValueError(f"Expected a 28 × H × W uint8 NPY stack: {path.name}")
    return a


def plan(stacks, cases, arms, *, available=False):
    work = []
    seen = set()
    root = Path(stacks).resolve(strict=True)
    for case in cases:
        case = identifier(case)
        shape = None
        for name in arms:
            arm = identifier(name)
            filename = f"{case}-{arm}.npy"
            if filename.casefold() in seen:
                raise ValueError(f"Duplicate output name {filename}")
            seen.add(filename.casefold())
            path = root / filename
            if available and not path.is_file():
                continue
            if path.resolve(strict=True).parent != root:
                raise ValueError("Stack escapes its directory")
            a = stack(path)
            _, h, w = a.shape
            if shape is not None and (h, w) != shape:
                raise ValueError(f"{case}: paired dimensions differ")
            shape = (h, w)
            work.append(
                {
                    "case": case,
                    "arm": arm,
                    "schedule": layout(h, w),
                    "path": path,
                    "output": filename,
                }
            )
            del a
    return work


def public_record(row):
    return {k: v for k, v in row.items() if k != "path"}


def validated_source(root):
    root = Path(root).resolve(strict=True)
    for module, expected in SOURCE.items():
        p = root / (module + ".py")
        data = p.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unreviewed {module} source")
    return root


def load_runtime(root, weights):
    root = validated_source(root)
    if digest(weights) != WEIGHT_SHA:
        raise ValueError("Reader v3 weight digest mismatch")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        min(0.8, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    sys.path.insert(0, str(root))
    for name in SOURCE:
        spec = importlib.util.find_spec(name)
        if not spec or Path(spec.origin).resolve() != (root / (name + ".py")).resolve():
            raise ValueError("Different reader source found on Python path")
        importlib.import_module(name)
    infer = sys.modules["infer"]
    return torch, infer, infer.model(weights)


def evaluate(infer, net, a):
    for side in a.shape[-2:]:
        if infer.starts(side, TILE) != starts(side):
            raise ValueError("Reader and declared lattices differ")
    return infer.predict(
        net, a, size=TILE, offset=0, mirror=True, batch=BATCH, views=VIEWS
    )


def write_views(path, raw, shape):
    if raw.shape != (4, *shape) or raw.dtype != np.float32:
        raise ValueError("Expected four float32 view planes")
    if path.exists():
        raise FileExistsError(path)
    for view in raw:
        if not (view.min() >= 0 and view.max() <= 1):
            raise ValueError("Prediction outside finite probability range")
    tmp = path.with_name(path.name + ".part")
    with tmp.open("xb") as file:
        np.save(file, raw, allow_pickle=False)
    expected = hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()
    reread = np.load(tmp, mmap_mode="r", allow_pickle=False)
    if (
        reread.shape != raw.shape
        or reread.dtype != raw.dtype
        or hashlib.sha256(reread).hexdigest() != expected
    ):
        raise ValueError("Readback verification failed")
    del reread
    tmp.replace(path)
    return digest(path)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def recipe():
    return {
        "weights_sha256": WEIGHT_SHA,
        "source_lf_sha256": SOURCE,
        "tile": TILE,
        "stride": STEP,
        "batch": BATCH,
        "forward_layers_half_open": [6, 23],
        "orientations": ["identity", "Y", "X", "YX"],
        "reuse": False,
    }


def pending_jobs(work, out, reports, resume):
    pending = []
    for row in work:
        dest = out / row["output"]
        receipt = reports / (dest.stem + ".json")
        # Compare dimensions against all prior arms of this case, even if this
        # invocation contains a single new input.
        if reports.is_dir():
            for prior in reports.glob(row["case"] + "-*.json"):
                old = json.loads(prior.read_text(encoding="utf8"))
                if old.get("case") != row["case"]:
                    continue
                if old["schedule"] != row["schedule"] or old["recipe"] != recipe():
                    raise ValueError(f"{prior.name}: incompatible schedule or recipe")
        if not (dest.exists() or receipt.exists()):
            pending.append(row)
            continue
        if not (resume and dest.is_file() and receipt.is_file()):
            raise FileExistsError(
                f"{dest.name}: choose a new destination, or verify with --resume"
            )
        old = json.loads(receipt.read_text(encoding="utf8"))
        if (
            any(old[k] != v for k, v in public_record(row).items())
            or old["recipe"] != recipe()
        ):
            raise ValueError("Stale run receipt")
        if (
            digest(row["path"]) != old["input_sha256"]
            or digest(dest) != old["output_sha256"]
        ):
            raise ValueError("Cached input or output changed")
        print("verified", dest.name, flush=True)
    return pending


def process_peak_mib():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes.wintypes import DWORD, HANDLE

        class Counters(ct.Structure):
            _fields_ = [
                ("cb", DWORD),
                ("faults", DWORD),
                ("peak", ct.c_size_t),
                ("tail", ct.c_size_t * 7),
            ]

        get = ct.windll.kernel32.GetCurrentProcess
        get.restype = HANDLE
        read = ct.windll.psapi.GetProcessMemoryInfo
        read.argtypes = HANDLE, ct.POINTER(Counters), DWORD
        c = Counters()
        if not read(get(), ct.byref(c), ct.sizeof(c)):
            raise ct.WinError()
        return c.peak / 2**20
    if sys.platform == "linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def run(args, work, runtime=None):
    out = args.output.resolve()
    reports = (args.reports or out / "reports").resolve()
    if out == args.stacks.resolve() or reports == args.stacks.resolve():
        raise ValueError("Keep source and output directories distinct")
    work = pending_jobs(work, out, reports, args.resume)
    if not work:
        print("No pending jobs")
        return runtime
    out.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    expected = sum(row["schedule"]["raw_view_bytes"] + 1024 for row in work)
    if shutil.disk_usage(out).free < expected:
        raise OSError("Insufficient space for full output views")
    cold = runtime is None
    if cold:
        runtime = load_runtime(args.reader_root, args.weights)
    torch, infer, net = runtime
    env = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
    }
    for i, job in enumerate(work):
        path = job["path"]
        before = path.stat()
        item = public_record(job)
        item.update(
            recipe=recipe(), environment=env, started_utc=datetime.now(UTC).isoformat()
        )
        item["input_sha256"] = digest(path)
        a = stack(path)
        if layout(*a.shape[-2:]) != item["schedule"]:
            raise ValueError("Input changed after preflight")
        print("start", item["output"], a.shape, flush=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        raw = evaluate(infer, net, a)
        torch.cuda.synchronize()
        item["seconds"] = time.perf_counter() - t
        item["gpu_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        item["gpu_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        item["cold_first_call"] = cold and i == 0
        shape = a.shape[-2:]
        del a
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Input changed during inference")
        dest = out / item["output"]
        item["output_sha256"] = write_views(dest, raw, shape)
        del raw
        item["process_peak_mib"] = process_peak_mib()
        item["finished_utc"] = datetime.now(UTC).isoformat()
        atomic_json(reports / (dest.stem + ".json"), item)
        print(
            "done",
            dest.name,
            round(item["seconds"], 3),
            round(item["gpu_allocated_mib"]),
            round(item["gpu_reserved_mib"]),
            flush=True,
        )
    return runtime


def watch(args):
    """Read only completed files. Retain one model across arriving inputs."""
    if not args.run:
        raise ValueError("The watcher requires --run")
    if args.poll_seconds < 1:
        raise ValueError("Poll interval must be positive")
    cases = json.loads(args.boxes.read_text(encoding="utf-8-sig")) if args.boxes else {}
    todo = {
        (identifier(case), identifier(arm)) for case in args.case for arm in args.arms
    }
    if len(todo) != len(args.case) * len(args.arms):
        raise ValueError("Duplicate case or arm")
    if args.boxes and any(k not in cases for k in args.case):
        raise ValueError("Missing declared case geometry")
    runtime = None
    until = time.monotonic() + args.idle_seconds
    last_done = None
    deadline = time.monotonic() + getattr(args, "max_seconds", 0)
    while todo:
        if getattr(args, "max_seconds", 0) > 0 and time.monotonic() >= deadline:
            print("runtime limit", sorted(todo), flush=True)
            break
        if args.stop_file is not None and args.stop_file.exists():
            print("watch stopped", len(todo), "remaining", flush=True)
            break
        found = [
            (case, arm)
            for case in args.case
            for arm in args.arms
            if (case, arm) in todo and (args.stacks / f"{case}-{arm}.npy").is_file()
        ]
        if found:
            case, arm = found[0]
            jobs = plan(args.stacks, [case], [arm])
            if args.boxes:
                _, _, w, h = cases[case]["box"]
                if jobs[0]["schedule"] != layout(h, w):
                    raise ValueError(f"{case}/{arm} does not match declared box")
            runtime = run(args, jobs, runtime)
            todo.remove((case, arm))
            last_done = time.monotonic()
            until = time.monotonic() + args.idle_seconds
            print("remaining", len(todo), flush=True)
        else:
            if args.idle_seconds > 0 and time.monotonic() >= until:
                print("idle timeout", sorted(todo), flush=True)
                break
            if (
                runtime is not None
                and last_done is not None
                and time.monotonic() - last_done >= 60
            ):
                runtime[0].cuda.empty_cache()
                last_done = None
                print("idle allocator cleared", flush=True)
            time.sleep(args.poll_seconds)
    return todo


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--stacks", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--reports", type=Path, help="Default is reports/ beneath output.")
    p.add_argument("--reader-root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--available", action="store_true", help="Process only stacks already present."
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Validate and skip already completed jobs.",
    )
    p.add_argument(
        "--run", action="store_true", help="Run local GPU inference after validation."
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Wait for final NPY names, one model per process.",
    )
    p.add_argument(
        "--boxes",
        type=Path,
        help="Optional case JSON with left, top, width, height box for the watcher.",
    )
    p.add_argument("--poll-seconds", type=int, default=5)
    p.add_argument("--idle-seconds", type=int, default=900)
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--max-seconds", type=int, default=0)
    args = p.parse_args()
    if args.watch:
        if not args.run or args.output is None or args.weights is None:
            p.error("A watcher needs --run, --weights and --output")
        sys.exit(3 if watch(args) else 0)
    work = plan(args.stacks, args.case, args.arms, available=args.available)
    if args.run:
        if args.output is None or args.weights is None:
            p.error("Need --weights and --output for GPU inference")
        run(args, work)
    else:
        print(json.dumps([public_record(row) for row in work], indent=2))
