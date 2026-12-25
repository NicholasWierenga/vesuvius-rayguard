"""Build a small comparison library outside the checkout with g++ and requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
REVISION = "54e1f07ad8097953035351f4b1db834ee1d59c99"
BASE = f"https://raw.githubusercontent.com/ScrollPrize/villa/{REVISION}/"


def put_source(session, directory, name, expected):
    dest = directory / name
    if not dest.is_relative_to(directory) or ".." in dest.parts:
        raise ValueError("Unexpected source path")
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return
    print(f"Fetching {name}", flush=True)
    response = session.get(BASE + name, timeout=(10, 45))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected:
        raise RuntimeError(f"Unexpected contents for {name} at {REVISION}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)


def build(work):
    repo = next((p for p in HERE.parents if (p / ".git").exists()), HERE)
    if HERE.parent.name == "evidence":
        repo = HERE.parent.parent
    if work.is_relative_to(repo):
        raise ValueError("Use a separate work directory outside the checkout")
    work.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CXX", "g++")
    subprocess.run([cc, "--version"], cwd=work, check=True)
    pinned = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    if pinned["revision"] != REVISION:
        raise ValueError("Source revision mismatch")
    src = work / "src" / REVISION
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retries))
        for name, digest in pinned["sha256"].items():
            put_source(session, src, name, digest)

    headers = src / "vc_reader/include"
    cpp = src / "vc_reader/src/cpp"
    installed = headers / "vc_reader/native"
    installed.mkdir(exist_ok=True)
    shutil.copyfile(cpp / "element_type.hpp", installed / "element_type.hpp")
    shutil.copyfile(HERE / "memory.hpp", cpp / "array.hpp")
    shutil.copyfile(HERE / "serial.hpp", cpp / "thread_pool.hpp")

    # Keep compiler scratch in the chosen directory. Compile one source at a time.
    env = {**os.environ, "TMPDIR": str(work), "TMP": str(work), "TEMP": str(work)}
    flags = [
        "-std=c++20", "-O1", "-ffp-contract=off", "-fno-strict-aliasing",
        "-I" + str(headers), "-I" + str(cpp),
        "--param", "ggc-min-expand=10", "--param", "ggc-min-heapsize=16384",
    ]
    if os.name != "nt":
        flags.append("-fPIC")

    def execute(*args):
        cmd = [cc, *flags, *args]
        print(" ".join(map(str, cmd)), flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)

    objects = []
    for unit in ("grid/grid.cpp", "composite/reduce.cpp", "display/display.cpp"):
        obj = work / (Path(unit).stem + ".o")
        execute("-c", cpp / unit, "-o", obj)
        objects.append(obj)
    extra = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else []
    library = work / ("oracle.dll" if os.name == "nt" else "oracle.so")
    execute(*extra, "-shared", HERE / "adapter.cpp", *objects, "-o", library)
    print(f"Built {library}\nSet RAYS_NATIVE_DIR to {work} before importing oracle.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.work_dir.expanduser().resolve())
