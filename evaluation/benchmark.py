#!/usr/bin/env python3
"""Crash-resilient, per-method benchmark runner. Inference never reads GT."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from prepare import ROOT, INPUTS, read

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / "data/benchmark/replicacad/results"
PHASES = [
    ("depth", "MOGE"),
    ("auto_segment", "SAM3"),
    ("generate", "SAM3D"),
    ("render", "ASSEMBLY"),
    ("match", "MAST3R"),
    ("initialize", "ASSEMBLY"),
    ("assemble", "ASSEMBLY"),
    ("finalize", "ASSEMBLY"),
]
# Every phase commits independently. Finalize failures cannot destroy assembly.
STAGES = {
    "depth": (None, 0),
    "shared": ("depth", 1),
    "sam3d": ("shared", 2),
    "render": ("sam3d", 3),
    "match": ("render", 4),
    "mast3r": ("match", 5),
    "assembled": ("mast3r", 6),
    "ours": ("assembled", 7),
    "assembled-no-ref": ("mast3r", 6),
    "ours-no-ref": ("assembled-no-ref", 7),
}
METHODS = ["sam3d", "mast3r", "ours-no-ref", "ours"]
LABELS = {
    "sam3d": "SAM 3D",
    "mast3r": "SAM 3D + MASt3R (pass 1)",
    "ours": "Ours",
    "ours-no-ref": "Ours w/o reference alignment",
}
VERSION = "dacn-replicacad-v1"


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for directory in ("scene_web", "evaluation"):
        for p in sorted((ROOT / directory).rglob("*.py")):
            if directory == "evaluation" and p.name not in {
                "benchmark.py",
                "ablation_worker.py",
            }:
                continue
            if "__pycache__" in p.parts:
                continue
            h.update(str(p.relative_to(ROOT)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def safe_room(room):
    p = Path(room)
    if not room or p.is_absolute() or ".." in p.parts or "." in p.parts:
        raise ValueError(f"Invalid room ID {room!r}")
    return room


def room_list(inputs, only=None, limit=None):
    rooms = [safe_room(r) for r in read(inputs / "manifest.json")["rooms"]]
    if len(set(rooms)) != len(rooms):
        raise ValueError("Duplicate frozen room IDs")
    if only:
        absent = set(only) - set(rooms)
        if absent:
            raise ValueError(f"Unknown rooms: {absent}")
        rooms = [r for r in rooms if r in only]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        rooms = rooms[:limit]
    return rooms


def archive_incomplete(folder):
    if folder.exists():
        archived = folder.with_name(folder.name + f".failed-{time.time_ns()}")
        folder.rename(archived)
        print(f"  preserved incomplete attempt: {archived}", flush=True)


def copy_file(src, dst):
    # Reflink where supported; otherwise independent copy, NEVER hardlink.
    subprocess.run(["cp", "--reflink=auto", "-p", "--", str(src), str(dst)], check=True)
    return dst


def copy_run(source, dest):
    # Upstream workers use relative files within request.directory. Keep each
    # completed checkpoint immutable, including before-assembly data.
    def ignore(directory, names):
        return [
            n
            for n in names
            if n in {"stage-complete.json", "prediction.json", "run.log", "assets.zip"}
        ]

    shutil.copytree(source, dest, copy_function=copy_file, ignore=ignore)


def child_env(seed):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.update(SCENE_WATCH="0", SCENE_BENCHMARK="1")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "4")
    return env


def worker_python(name):
    return os.environ.get(
        f"SCENE_{name}_PYTHON", f"/venv/scene-{name.lower()}/bin/python"
    )


def run_child(command, folder, env=None, cwd=ROOT):
    started = time.perf_counter()
    with (folder / "run.log").open("a") as log:
        log.write("\n$ " + " ".join(map(str, command)) + "\n")
        log.flush()
        subprocess.run(
            [str(x) for x in command],
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return time.perf_counter() - started


def manifest_from_stage(folder, stage, seconds):
    if stage == "sam3d":
        req = read(folder / "request.json")
        assets = req["assets"]
        with np.load(folder / "geometry.npz", allow_pickle=False) as d:
            K = d["intrinsics"].tolist()
        with Image.open(folder / "media.png") as im:
            size = list(im.size)
        up = read(folder / "scene-frame.json")["gravity"]["up"]
        transforms = {a["id"]: a["initial_pose"]["matrix"] for a in assets}
    elif stage == "mast3r":
        meta = read(folder / "geometry.json")
        assets = meta["assets"]
        plan = read(folder / "initialization.json")
        K, size, up = meta["K"], meta["size"], plan["up"]
        transforms = {}
        for a in assets:
            pose = (
                plan["records"][a["id"]]["pose"]
                if a["kind"] != "plane"
                else a["normalized_pose"]
            )
            transforms[a["id"]] = (
                np.asarray(pose["matrix"]) @ np.asarray(a["normalization"])
            ).tolist()
    else:
        meta = read(folder / "geometry.json")
        assets = meta["assets"]
        report = read(folder / "report.json")
        K, size, up = report["K"], report["image_size_wh"], meta["gravity"]["up"]
        transforms = {a["id"]: a["transform_original"] for a in report["objects"]}
    objects = [
        {
            "id": a["id"],
            "kind": "structure" if a["kind"] == "plane" else "solid",
            "path": a["id"] + ".glb",
            "transform": transforms[a["id"]],
        }
        for a in assets
        if a["id"] in transforms
    ]
    if not all((folder / o["path"]).is_file() for o in objects):
        raise RuntimeError("Missing exported mesh")
    return {
        "coordinate_space": "gl_camera_metres",
        "K": K,
        "image_size_wh": size,
        "up": up,
        "objects": objects,
        "runtime_seconds": seconds,
        "method": stage,
        "method_label": LABELS[stage],
        "input_protocol": "RGB + shared predicted frontend",
        "runtime_scope": "cumulative inference subprocess wall time, includes model loads, excludes checkpoint copies and metrics",
    }


class Runner:
    def __init__(self, args):
        self.a = args
        self.base = args.output.resolve()
        self.inputs = args.inputs.resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        from scene_web.web.assembly_api import AssemblyOptions

        self.options = AssemblyOptions(
            **(read(args.options) if args.options else {})
        ).model_dump()
        # Distinct option/code/input versions must never share a cache silently.
        identity = {
            "version": VERSION,
            "code_hash": code_hash(),
            "options": self.options,
            "inputs": str(self.inputs),
            "manifest_sha256": hash_file(self.inputs / "manifest.json"),
        }
        p = self.base / "benchmark-config.json"
        if p.exists() and read(p) != identity:
            raise RuntimeError(
                "Benchmark code/options/input changed. Choose a new --output directory."
            )
        if not p.exists():
            atomic(p, identity)
        self.identity = identity

    def folder(self, stage, room):
        return self.base / "runs" / stage / room

    def signature(self, stage, room, parent=None):
        result = {
            "version": VERSION,
            "stage": stage,
            "room": room,
            "rgb_sha256": hash_file(self.inputs / room / "rgb.png"),
            "options": self.options,
            "code_hash": self.identity["code_hash"],
        }
        if parent is not None:
            result["parent_sha256"] = hash_file(parent / "stage-complete.json")
        return result

    def cached(self, folder, signature):
        marker = folder / "stage-complete.json"
        if not marker.is_file():
            return None
        doc = read(marker)
        if doc["signature"] != signature:
            raise RuntimeError(f"Cache mismatch: {folder}; use a fresh --output")
        if signature["stage"] in METHODS:
            path = folder / "prediction.json"
            if not path.is_file():
                raise RuntimeError(f"Completed prediction missing: {path}")
            for row in read(path)["objects"]:
                if not (path.parent / row["path"]).is_file():
                    raise RuntimeError(f"Completed mesh missing: {row['path']}")
        print(f"  cached {signature['stage']}: {signature['room']}", flush=True)
        return doc

    def stage(self, name, room):
        prev, idx = STAGES[name]
        parent = self.stage(prev, room) if prev else None
        folder = self.folder(name, room)
        signature = self.signature(name, room, parent)
        if self.cached(folder, signature):
            return folder
        archive_incomplete(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        if parent:
            copy_run(parent, folder)
            spec = read(folder / "request.json")
            elapsed = read(parent / "stage-complete.json")["phase_seconds"].copy()
        else:
            folder.mkdir()
            shutil.copyfile(self.inputs / room / "rgb.png", folder / "media.png")
            spec = {
                "id": hashlib.sha256(room.encode()).hexdigest()[:32],
                "assets": [],
                "options": self.options,
            }
            elapsed = {}
        spec.update(root=str(ROOT), directory=str(folder), options=self.options)
        atomic(folder / "request.json", spec)
        phase, model = PHASES[idx]
        if phase == "assemble":
            from scene_web.web.resume import backup_assembly

            backup_assembly(folder)
        env = child_env(self.options["seed"])
        entry = ROOT / "scene_web/worker_auto.py"
        if name == "assembled-no-ref":
            entry = HERE / "ablation_worker.py"
        print(f"  running {name}/{room} [{phase}]", flush=True)
        elapsed[phase] = run_child(
            [worker_python(model), "-u", entry, folder / "request.json", phase],
            folder,
            env,
        )
        total = sum(elapsed.values())
        if name in METHODS:
            atomic(folder / "prediction.json", manifest_from_stage(folder, name, total))
        atomic(
            folder / "stage-complete.json",
            {
                "signature": signature,
                "phase_seconds": elapsed,
                "runtime_seconds": total,
            },
        )
        return folder


def write_csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def infer(args):
    runner = Runner(args)
    rooms = room_list(runner.inputs, args.room, args.limit)
    targets = ["ours", "ours-no-ref"] if args.method == "all" else [args.method]
    failures = []
    consecutive = 0
    for idx, room in enumerate(rooms, 1):
        print(f"\n[{idx}/{len(rooms)}] {room}", flush=True)
        failed = False
        for method in targets:
            try:
                runner.stage(method, room)
            except Exception as e:
                print(f"FAILED {method}/{room}: {e}", flush=True)
                failures.append({"room": room, "method": method, "error": str(e)})
                failed = True
                # Avoid immediately repeating an upstream failure in the other branch.
                if not (runner.folder("mast3r", room)/"stage-complete.json").exists():
                    break
        atomic(runner.base / "status" / "inference.json", {
            "selected": rooms, "attempted": idx, "failures": failures,
            "completed": {m: sum((runner.folder(m,r)/"stage-complete.json").exists() for r in rooms) for m in METHODS}})
        consecutive = consecutive + 1 if failed else 0
        if failed and (idx == 1 or consecutive >= 3):
            print("Stopping to avoid wasting GPU on repeated failures. Fix and rerun the same command.", flush=True)
            break
    return bool(failures)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "status"])
    parser.add_argument("method", choices=list(STAGES) + ["all"], nargs="?", default="all")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--options", type=Path)
    parser.add_argument("--room", action="append")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    a.output.mkdir(parents=True, exist_ok=True)
    # One GPU job per benchmark root; crash automatically releases flock.
    with (a.output / "benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(
                "Another benchmark command is running in this output directory"
            )
        if a.action == "status":
            rooms = room_list(a.inputs, a.room, a.limit)
            for m in list(STAGES):
                done = sum(
                    (a.output / "runs" / m / r / "stage-complete.json").is_file()
                    for r in rooms
                )
                print(f"{m:18s} {done}/{len(rooms)}")
            return 0
        return int(infer(a))


if __name__ == "__main__":
    raise SystemExit(main())
