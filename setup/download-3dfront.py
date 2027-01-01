#!/usr/bin/env python3
"""Select a reproducible subset of MIDI's 3D-FRONT test rooms."""

import argparse
import json
import random
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://huggingface.co/datasets/huanngzh/3D-Front"
REVISION = "156fc53"
RENDER = "3D-FRONT-TEST-RENDER.tar.gz"
SCENE = "3D-FRONT-TEST-SCENE.tar.gz"
FILES = ("meta.json", "render_0000.webp", "depth_0000.exr", "semantic_0000.png")


def download(name, cache):
    path = cache / name
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {name}", flush=True)
        urlretrieve(f"{REPO}/resolve/{REVISION}/{name}", temp)
        temp.replace(path)
    return path


def parts(member, prefix):
    p = PurePosixPath(member.name)
    if (
        member.isfile()
        and not p.is_absolute()
        and ".." not in p.parts
        and len(p.parts) >= 4
        and p.parts[0] in (prefix, prefix.replace("-TEST", ""))
    ):
        return p.parts[1:]
    return None


def candidates(archive):
    rooms = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            p = parts(member, "3D-FRONT-TEST-RENDER")
            if p and len(p) == 3 and p[-1] in FILES:
                rooms.setdefault("/".join(p[:2]), set()).add(p[-1])
    return sorted(room for room, files in rooms.items() if set(FILES) <= files)


def extract(archive, prefix, rooms, output, meshes=False):
    found = {room: set() for room in rooms}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            p = parts(member, prefix)
            if not p or "/".join(p[:2]) not in found:
                continue
            room = "/".join(p[:2])
            if not meshes and (len(p) != 3 or p[-1] not in FILES):
                continue
            target = output.joinpath(*p)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            found[room].add(p[-1])
    for room, files in found.items():
        if (meshes and not any(f.lower().endswith(".glb") for f in files)) or (
            not meshes and not set(FILES) <= files
        ):
            raise RuntimeError(f"Missing required files for {room} in {archive.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "data/3dfront")
    parser.add_argument("--with-meshes", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    out = args.output.resolve()
    cache = out / "archives"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    render = download(RENDER, cache)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if (previous["count"], previous["seed"], previous["revision"]) != (
            args.count,
            args.seed,
            REVISION,
        ):
            parser.error("Existing subset differs; use a different --output directory.")
        rooms = previous["rooms"]
    else:
        print("Indexing test rooms...", flush=True)
        pool = candidates(render)
        if len(pool) < args.count:
            raise RuntimeError(
                f"Only {len(pool)} complete rooms found; requested {args.count}"
            )
        rooms = sorted(random.Random(args.seed).sample(pool, args.count))
    extract(render, "3D-FRONT-TEST-RENDER", rooms, out / "render")
    if args.with_meshes:
        extract(
            download(SCENE, cache),
            "3D-FRONT-TEST-SCENE",
            rooms,
            out / "scene",
            meshes=True,
        )
    manifest.write_text(
        json.dumps(
            {
                "source": REPO,
                "revision": REVISION,
                "split": "test",
                "count": args.count,
                "seed": args.seed,
                "frame": "0000",
                "rooms": rooms,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Prepared {len(rooms)} rooms at {out}")


if __name__ == "__main__":
    main()
