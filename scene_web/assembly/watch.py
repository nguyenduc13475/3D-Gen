"""Replay data: normalized mesh-local geometry, camera-space poses, fixed world map.

No optimization decisions are made here. All events are actual recorded states.
"""

import json
import os
from pathlib import Path

import numpy as np

from scene_web.common.json_io import finite_json


def enabled():
    return os.environ.get("SCENE_WATCH", "1").lower() not in {"0", "false", "off"}


def publish(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(finite_json(value), separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def camera_info(ev):
    W = json.loads((ev.folder / "scene-frame.json").read_text())["camera_to_world"]
    return {
        "camera_to_world": W,
        "K": ev.k.tolist(),
        "image_size_wh": list(ev.size),
        "near": ev.near,
        "far": ev.far,
        "projection": ev.proj.tolist(),
    }


def sample_cloud(points, valid, limit):
    # Evenly spaced valid pixel indices, deterministic and bounded.
    ids = np.flatnonzero(valid.reshape(-1))
    if len(ids) > limit:
        ids = ids[np.linspace(0, len(ids) - 1, limit, dtype=np.int64)]
    xyz = points.reshape(-1, 3)[ids].astype(np.float32, copy=True)
    xyz[:, 1:] *= -1  # MoGe CV -> GL camera, exactly once
    return xyz


def prepare_cloud(folder):
    path = folder / "watch-moge.json"
    if path.is_file():
        return
    with np.load(folder / "geometry.npz", allow_pickle=False) as d:
        points = d["points"]
        valid = d["mask"].astype(bool)
    valid &= np.isfinite(points).all(-1) & (points[..., 2] > 0)
    rows = json.loads((folder / "auto-objects.json").read_text())
    with np.load(folder / "auto-masks.npz", allow_pickle=False) as d:
        masks = d["masks"]
    if masks.shape != (len(rows), *valid.shape):
        raise ValueError("Watch: native mask/pointmap shape mismatch")
    solids = [(i, a) for i, a in enumerate(rows) if a["kind"] != "plane"]
    limit = min(3000, max(1, 60000 // max(1, len(solids))))
    publish(
        path,
        {
            "space": "gl_camera_metres",
            "objects": {
                a["id"]: sample_cloud(points, valid & masks[i].astype(bool), limit)
                for i, a in solids
            },
        },
    )


def field_samples(grid, pitch, limit=12000):
    # Balance signs rather than missing thin interiors on a coarse lattice.
    flat = grid.ravel()
    groups = (flat < 0, (flat >= 0) & (flat <= 2 * pitch), flat > 2 * pitch)
    chunks = []
    for group, cap in zip(groups, (limit // 2, limit // 3, limit // 6)):
        ids = np.flatnonzero(group & np.isfinite(flat))
        if len(ids) > cap:
            ids = ids[np.linspace(0, len(ids) - 1, cap, dtype=np.int64)]
        chunks.append(ids)
    ids = np.concatenate(chunks)
    return np.column_stack((*np.unravel_index(ids, grid.shape), flat[ids]))


def mast3r_visuals(folder, aid, pass_name="first"):
    folder = Path(folder)
    names = {
        "source": f"{aid}-mast3r-{pass_name}-source.png",
        "target": f"{aid}-mast3r-{pass_name}-target.png",
        "pairs": f"{aid}-mast3r-{pass_name}-pairs.png",
    }
    result = {key: name for key, name in names.items() if (folder / name).is_file()}
    meta = folder / f"{aid}-mast3r-{pass_name}-debug.json"
    if meta.is_file():
        result["meta"] = json.loads(meta.read_text())
    return result or None


def prepare_base(ev, emit):
    from scene_web.assembly.scene_export import export, load_export_proxies

    prepare_cloud(ev.folder)
    base = ev.folder / "watch-base.json"
    if base.is_file() and (ev.folder / "watch.glb").is_file():
        old = json.loads(base.read_text())
        if old.get("version") == 2 and [a["id"] for a in old["assets"]] == [
            a["id"] for a in ev.assets
        ]:
            return old
    camera = camera_info(ev)
    poses = [a["normalized_pose"] for a in ev.assets]
    proxies = load_export_proxies(ev, emit)
    export(
        ev,
        {"active": [True] * len(poses), "poses": poses},
        ev.folder / "watch.glb",
        camera,
        proxies,
    )
    assets = []
    for i, a in enumerate(ev.assets):
        aid = a["id"]
        plane = a.get("kind") == "plane"
        assets.append(
            {
                "id": aid,
                "name": a["name"],
                "kind": a["kind"],
                "faces": len(proxies[i].faces),
                "sam3d": poses[i],
                "first": None,
                "mast3r_first_visuals": mast3r_visuals(ev.folder, aid),
                "warnings": a.get("warnings", []),
            }
        )
        if plane:
            continue  # optimizer uses analytic finite planes, not their cached SDF
        with np.load(ev.geometry_path(i), allow_pickle=False) as d:
            grid = d["sdf"]
            stride = max(1, int(np.ceil(max(grid.shape) / 34)))
            # Exact stored grid nodes, subsampled only for visualization.
            indices = [
                np.unique(np.r_[np.arange(0, n, stride), n - 1]).astype(int)
                for n in grid.shape
            ]
            values = grid[np.ix_(*indices)]
            publish(
                ev.folder / f"{aid}-watch-field.json",
                {
                    "origin": d["origin"],
                    "axes": d["sdf_axes"],
                    "pitch": float(d["pitch"]),
                    "original_shape": list(grid.shape),
                    "indices": indices,
                    "values": values.astype(np.float32).ravel(),
                    "stride": stride,
                    "samples": field_samples(grid, float(d["pitch"])),
                    "repair": a.get("sdf_repair"),
                    "negative_nodes": int(np.count_nonzero(grid < 0)),
                    "positive_nodes": int(np.count_nonzero(grid > 0)),
                    "surface": d["points"],
                    "interior": d["interior"],
                    "bounds": d["bounds"],
                },
            )
    doc = {
        "version": 2,
        "camera": camera,
        "assets": assets,
        "order": [],
        "status": "sam3d",
        "completed": [],
        "current": None,
        "committed": {},
    }
    publish(base, doc)
    return doc


def prepare_from_spec(spec, emit):
    """CPU-only export after geometry preparation, without constructing a renderer."""
    from types import SimpleNamespace

    from scene_web.geometry.geometry_math import intrinsics_to_gl_projection
    from scene_web.geometry.mesh_io import load_normalized_parts

    folder = Path(spec["directory"])
    meta = json.loads((folder / "geometry.json").read_text())
    assets = meta["assets"]
    ev = SimpleNamespace(
        folder=folder,
        assets=assets,
        k=np.asarray(meta["K"]),
        size=meta["size"],
        near=meta["near"],
        far=meta["far"],
        geometry_path=lambda i: folder / f"{assets[i]['id']}-geometry.npz",
    )
    ev.proj = intrinsics_to_gl_projection(ev.k, *ev.size, ev.near, ev.far)
    # Only load original parts if the lightweight scene has not already been built.
    prepare_cloud(folder)
    base = folder / "watch-base.json"
    if base.is_file() and (folder / "watch.glb").is_file():
        old = json.loads(base.read_text())
        if old.get("version") == 2 and [a["id"] for a in old["assets"]] == [
            a["id"] for a in assets
        ]:
            return old
    ev.meshes = [load_normalized_parts(folder, a) for a in assets]
    return prepare_base(ev, emit)


def first_stage(spec, emit, plan=None):
    folder = Path(spec["directory"])
    doc = prepare_from_spec(spec, emit)
    first = json.loads((folder / "matched.json").read_text())
    second_path = folder / "second-matched.json"
    second = json.loads(second_path.read_text()) if second_path.is_file() else {}
    for a in doc["assets"]:
        aid = a["id"]
        rec = first.get(aid, {})
        a.update(
            first=rec.get("pose") or a["sam3d"],
            first_match=rec,
            mast3r_first_visuals=mast3r_visuals(folder, aid),
            mast3r_second_visuals=mast3r_visuals(folder, aid, "second"),
            second_match=second.get(aid),
        )
        if plan and aid in plan["records"]:
            a["bottom_height"] = plan["records"][aid]["bottom_height"]
        if a["kind"] != "plane":
            pair = pairs(folder, aid, "first-correspondence")
            if pair is not None:
                publish(folder / f"{aid}-watch-first.json", pair)
    doc.update(status="mast3r", order=plan["order"] if plan else [])
    publish(folder / "watch.json", doc)
    return doc


def begin(ev, plan, emit):
    # Starting assembly always resets replay state, even when resuming old inputs.
    doc = first_stage(ev.spec, emit, plan)
    doc["status"] = "assembling"
    publish(ev.folder / "watch.json", doc)


def update(folder, **changes):
    p = Path(folder) / "watch.json"
    doc = json.loads(p.read_text())
    doc.update(changes)
    publish(p, doc)


def pairs(folder, aid, suffix):
    p = Path(folder) / f"{aid}-{suffix}.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as d:
        return {
            k: d[k] for k in ("xyz", "target_xyz", "target_uv", "weights") if k in d
        }


class Watch:
    def __init__(self, ev, i, fixed_ids, initialized):
        self.ev, self.i = ev, i
        self.aid = ev.assets[i]["id"]
        self.path = ev.folder / f"{self.aid}-watch.json"
        self.doc = {
            "id": self.aid,
            "fixed_ids": fixed_ids,
            "stages": [],
            "iterations": [],
            "first_match": initialized["first_match"],
            "second_match": initialized["second_match"],
            "first_visuals": mast3r_visuals(ev.folder, self.aid),
            "second_visuals": mast3r_visuals(ev.folder, self.aid, "second"),
            "first_pairs": pairs(ev.folder, self.aid, "first-correspondence"),
            "second_pairs": pairs(ev.folder, self.aid, "correspondence"),
        }
        self.flush()
        update(ev.folder, current=self.aid)

    def flush(self):
        publish(self.path, self.doc)

    def stage(self, name, pose, **detail):
        self.doc["stages"].append(dict(stage=name, pose=pose, **detail))
        self.flush()

    def reference(self, frame):
        self.doc["reference"] = frame
        self.doc["mapped_pairs"] = pairs(
            self.ev.folder, self.aid, "reference-correspondence"
        )
        path = self.ev.folder / f"{self.aid}-watch-anchors.json"
        self.doc["anchors"] = json.loads(path.read_text()) if path.is_file() else None
        self.flush()

    def iteration(self, row, flush=False):
        self.doc["iterations"].append(row)
        if flush:
            self.flush()

    def finish(self, result):
        self.doc["result"] = {
            k: result.get(k)
            for k in ("accepted", "reason", "warnings", "final_bbox_gate", "final_pose")
        }
        self.stage(
            "acceptance",
            result["final_pose"],
            accepted=result["accepted"],
            reason=result["reason"],
        )
        p = self.ev.folder / "watch.json"
        doc = json.loads(p.read_text())
        committed = dict(doc["committed"])
        if result["accepted"]:
            committed[self.aid] = result["final_pose"]
        update(
            self.ev.folder,
            completed=doc["completed"] + [self.aid],
            current=None,
            committed=committed,
        )
