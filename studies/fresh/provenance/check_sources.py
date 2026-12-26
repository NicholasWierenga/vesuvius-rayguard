"""Read-only source comparison for the 14-arm study. No solver imports or CT access."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

LOCK = "9c853450d0329243a7cb839fdca3728e4722a27abb60d4eb8a5e36c6a7322d56"
PATCH = "aff6ee064bfeda584b719d204d59973c8182a27ad1fb475f9f2a465ac683c9b5"
HISTORY = ("9cfd93dd18bd080e9641056559d1deec7760d12c", "87d7fd9214cfc2f396fa0edd2a9102c53b5ae137")
INCLUDES = b'#include "gap_check.inc"\n#include "spacing.inc"'
CODE = (".py", ".inc", ".cpp", ".hpp")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def text(b):
    return b.replace(b"\r\n", b"\n").rstrip(b"\n")


def require(ok, where):
    if not ok:
        raise ValueError(where)


def read_study(root, layout):
    eols = json.loads(layout.read_bytes()) if layout else {}

    def checked(key, digest):
        b = (root / key).read_bytes()
        if sha(b) != digest:
            lines = b.replace(b"\r\n", b"\n").split(b"\n")
            mask = eols.get(key, [])
            for i in range(len(lines)-1) if mask == "all" else mask:
                lines[i] += b"\r"
            b = b"\n".join(lines)
        require(sha(b) == digest, f"Frozen hash mismatch: {key}")
        return b

    lock = json.loads(checked("lock/treatments.json", LOCK))
    reg = json.loads(checked("lock/registration.json", lock["registration"]))
    pins = lock["source_pins"]
    require(reg["rounded_gate_freeze"] == pins["rounded_solver/freeze.json"], "Gate freeze")
    frozen_gate = json.loads(checked("rounded_solver/freeze.json", reg["rounded_gate_freeze"]))
    files = {k: checked(k, v) for k, v in pins.items() if k.endswith(CODE)}
    for k in ("gate.py", "gate.cpp"):
        require(sha(files["rounded_solver/" + k]) == frozen_gate["files"][k], k)
    for k, data in files.items():
        if k.startswith("full-qa/"):
            require(sha(data) == frozen_gate["files"]["../" + k], k)
    return files, reg["mandatory"] + list(lock["extra"]), reg["rounded_gate_freeze"]


def history(repo, public):
    names = ["grid.py", "guard.py", "kernel.cpp", "preserve.py", "rounded_gate.cpp"]
    result = {}
    for commit in HISTORY:
        source = {}
        for name in names:
            proc = subprocess.run(["git", "--no-lazy-fetch", "--no-optional-locks", "-C", str(repo),
                                   "cat-file", "blob", f"{commit}:rayguard/{name}"], capture_output=True)
            source[name] = proc.stdout if proc.returncode == 0 else None
        require(source["kernel.cpp"] is not None, f"Missing local history at {commit}")
        require(text(source["grid.py"]) == public("grid.py"), "Grid history differs")
        same = text(source["guard.py"]) == public("guard.py")
        require(same == (commit == HISTORY[1]), "Unexpected historical Guard")
        if same:
            base = public("kernel.cpp").split(b'#include "conserve.inc"')[0]
            for line in (b"    Tri() = default;\n", b"    Interval() = default;\n"):
                base = base.replace(line, b"")
            require(text(base) == text(source["kernel.cpp"]), "Changed legacy kernel body")
        result[commit] = {"guard_python_matches": same,
                          "preserve_present": source["preserve.py"] is not None,
                          "rounded_gate_present": source["rounded_gate.cpp"] is not None}
    return result


def check(args):
    source, names, freeze = read_study(args.study, args.line_endings)
    report = {"treatments_sha256": LOCK, "registered_arms": names,
              "verified_source_files": len(source), "gate_freeze": freeze}
    active = lambda name: text(source["active/rayguard/" + name])
    headers = lambda name: text(source["full-qa/rayguard/" + name])
    require(active("kernel.cpp") == headers("kernel.cpp") + b"\n" + INCLUDES, "Active kernel")
    for key in source:
        if key.startswith("full-qa/") and not key.endswith("kernel.cpp"):
            name = Path(key).name
            require(active(name) == headers(name), f"Header difference: {name}")
    gate = text(source["rounded_solver/gate.cpp"])
    report["gate_cpp_normalized_sha256"] = sha(gate)
    if args.tree:
        public = lambda name: text((args.tree / "rayguard" / name).read_bytes())
        for name in ("grid.py", "guard.py", "preserve.py", "sample.py", "adaptive_refine.hpp",
                     "conserve.inc", "polish.inc", "kernel.cpp"):
            require(public(name) == headers(name), f"Publication differs: {name}")
        for name in ("ablate.py", "methods.py"):
            require(text((args.tree/"evidence"/name).read_bytes()) ==
                    text(source["active/evidence/" + name]), name)
        require(gate == public("rounded_gate.cpp"), "Publication gate C++")
        require(public("rounded_gate.py") != text(source["rounded_solver/gate.py"]),
                "Unexpected frozen wrapper in publication")
        report.update(tree_gate_matches=True, tree_wrapper_matches=False)
        if args.history:
            report["historical_git"] = history(args.tree, public)
    if args.pack:
        manifest = json.loads((args.pack/"inventory.json").read_bytes())
        archive = args.pack/"trajectory-overlay.zip"
        require(sha(archive.read_bytes()) == manifest["overlay_sha256"] == PATCH, "Overlay hash")
        require(manifest["source_freeze"] == freeze, "Overlay freeze")
        matches, changes = [], []
        with zipfile.ZipFile(archive) as z:
            for item in manifest["files"]:
                path = item["path"]
                if not path.endswith(CODE):
                    continue
                b = z.read(path)
                require(sha(b) == item["sha256"], f"Overlay entry: {path}")
                if args.tree:
                    current = (args.tree/path).read_bytes()
                    if text(b) != text(current):
                        changes.append({"file": path, "tree_sha256": sha(text(current)),
                                        "pack_sha256": sha(text(b))})
                matches.append(path)
            require(text(z.read("rayguard/rounded_gate.cpp")) == gate, "Overlay gate C++")
        report["verified_overlay_sources"] = matches
        if args.tree:
            report["tree_changes_vs_pack"] = changes
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path, help="Study source tree or prepared replay workspace")
    ap.add_argument("--line-endings", type=Path, help="Recorded layout for LF-normalized copies")
    ap.add_argument("--tree", type=Path, help="Full comparison tree with rounded overlay applied")
    ap.add_argument("--history", action="store_true", help="Also check locally present historical Git blobs")
    ap.add_argument("--pack", type=Path, help="Folder with inventory.json and trajectory-overlay.zip")
    a = ap.parse_args()
    if a.history and not a.tree:
        ap.error("--history requires --tree")
    check(a)
