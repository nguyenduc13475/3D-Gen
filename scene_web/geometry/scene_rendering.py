"""Render camera previews and MASt3R inputs from actual meshes."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_web.geometry.geometry_math import (
    intrinsics_to_gl_projection,
    resize_intrinsics,
)


def save_scene_preview(ev, state, preview):
    with Image.open(ev.folder / "media.png") as im:
        size = im.size
    w, h = size
    k = resize_intrinsics(ev.k, ev.size, size)
    proj = intrinsics_to_gl_projection(k, w, h, ev.near, ev.far)
    image = np.full((h, w, 3), 245, np.uint8)
    depth = np.full((h, w), np.inf)
    for i, active in enumerate(state["active"]):
        if not active:
            continue
        matrix = np.asarray(state["poses"][i]["matrix"])
        rgb, _, z = ev.renderer.render(ev.meshes[i], matrix, proj, size)
        hit = z < depth
        image[hit] = np.uint8(np.clip(rgb[hit], 0, 1) * 255)
        depth[hit] = z[hit]
    Image.fromarray(image).save(preview)


def render_matching_inputs(spec):
    folder = Path(spec["directory"])
    meta = json.loads((folder / "geometry.json").read_text())
    from scene_web.geometry.mesh_io import load_normalized_parts
    from scene_web.geometry.renderer import Renderer

    k = np.asarray(meta["K"], float)
    w, h = meta["size"]
    p = intrinsics_to_gl_projection(k, w, h, meta["near"], meta["far"])
    renderer = Renderer()
    for a in meta["assets"]:
        if a.get("kind") == "plane":
            continue
        asset_id = a["id"]
        rgb, xyz, depth = renderer.render(
            load_normalized_parts(folder, a),
            np.asarray(a["normalized_pose"]["matrix"], float),
            p,
            (w, h),
        )
        Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(
            folder / f"{asset_id}-aligned-camera.png"
        )
        np.savez_compressed(
            folder / f"{asset_id}-aligned-camera.npz",
            xyz=np.asarray(xyz, np.float32),
            hit=np.isfinite(depth),
        )


def render_refined_inputs(spec):
    """Render pass-one poses in the assembly environment before pass two."""
    folder = Path(spec["directory"])
    meta = json.loads((folder / "geometry.json").read_text())
    first = json.loads((folder / "matched.json").read_text())
    from scene_web.geometry.mesh_io import load_normalized_parts
    from scene_web.geometry.renderer import Renderer

    size = tuple(meta["size"])
    proj = intrinsics_to_gl_projection(
        np.asarray(meta["K"]), *size, meta["near"], meta["far"]
    )
    renderer = Renderer()
    for a in meta["assets"]:
        if a.get("kind") == "plane":
            continue
        aid = a["id"]
        pose = first[aid]["pose"] or a["normalized_pose"]
        rgb, xyz, depth = renderer.render(
            load_normalized_parts(folder, a), np.asarray(pose["matrix"]), proj, size
        )
        Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(
            folder / f"{aid}-refined-camera.png"
        )
        np.savez_compressed(
            folder / f"{aid}-refined-camera.npz",
            xyz=np.asarray(xyz, np.float32),
            hit=np.isfinite(depth) & (depth > 0),
        )
