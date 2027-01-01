"""GPU workers for external baselines; no access to GT files."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def save(path, doc):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False))
    tmp.replace(path)


def shared_inputs(folder):
    rgb = np.asarray(Image.open(folder / "media.png").convert("RGB"))
    rows = json.loads((folder / "auto-objects.json").read_text())
    with np.load(folder / "auto-masks.npz") as f:
        masks = f["masks"].astype(bool)
    with np.load(folder / "geometry.npz") as f:
        points = f["points"]
        valid = f["mask"].astype(bool)
        K = f["intrinsics"]
    if (
        len(rows) != len(masks)
        or masks.shape[1:] != rgb.shape[:2]
        or points.shape != (*rgb.shape[:2], 3)
    ):
        raise ValueError("Shared RGB/mask/depth shape mismatch")
    valid &= np.isfinite(points).all(-1) & (points[..., 2] > 0)
    up = json.loads((folder / "scene-frame.json").read_text())["gravity"]["up"]
    items = [
        (str(r["id"]), m)
        for r, m in zip(rows, masks)
        if r["kind"] != "plane" and m.any()
    ]
    return rgb, items, points, valid, K, up


def midi(a, rgb, items):
    import torch
    import trimesh
    from midi.pipelines.pipeline_midi import MIDIPipeline
    from scripts.inference_midi import run_midi

    if len(items) > 255:
        raise ValueError("Too many instances for MIDI label image")
    labels = np.zeros(rgb.shape[:2], np.uint8)
    for i, (_, mask) in enumerate(items, 1):
        labels[mask] = i
    active = [(i, aid) for i, (aid, _) in enumerate(items, 1) if np.any(labels == i)]
    objects = []
    if active:
        pipe = MIDIPipeline.from_pretrained(str(a.weights)).to(
            device="cuda", dtype=torch.bfloat16
        )
        pipe.init_custom_adapter(
            set_self_attn_module_names=[f"blocks.{i}" for i in range(8, 13)]
        )
        scene = run_midi(
            pipe,
            Image.fromarray(rgb),
            Image.fromarray(labels),
            seed=a.seed,
            num_inference_steps=50,
            guidance_scale=7.0,
            do_image_padding=False,
        )
        if not isinstance(scene, trimesh.Scene):
            raise TypeError(f"Unexpected MIDI output {type(scene)}")
        nodes = list(scene.graph.nodes_geometry)
        indexed = all(name.startswith("instance-") for name in scene.geometry)
        if not indexed and (len(nodes) != len(active) or len(scene.geometry) != len(active)):
            raise ValueError("MIDI mesh/instance count mismatch")
        seen = set()
        for position, name in enumerate(scene.geometry):
            j = int(name.removeprefix("instance-")) if indexed else position
            if not 0 <= j < len(active) or j in seen:
                raise ValueError(f"Invalid MIDI instance index: {j}")
            seen.add(j)
            idx, aid = active[j]
            ns = [n for n in nodes if scene.graph[n][1] == name]
            if len(ns) != 1:
                raise ValueError("Ambiguous MIDI scene geometry")
            mat, _ = scene.graph[ns[0]]
            m = scene.geometry[name].copy()
            m.apply_transform(mat)
            path = f"object-{idx:03d}.glb"
            m.export(a.output / path)
            objects.append({"id": aid, "path": path, "kind": "solid"})
        missing = [aid for j, (_, aid) in enumerate(active) if j not in seen]
        print(f"MIDI retained {len(objects)}/{len(active)} instances", flush=True)
        print(f"MIDI missing IDs: {missing}", flush=True)
        if not objects:
            raise RuntimeError("MIDI generated no valid meshes")
    save(
        a.output / "native.json",
        {
            "coordinate_space": "midi_native_normalized",
            "objects": objects,
            "worker_seconds": time.perf_counter() - a.start,
            "seed": a.seed,
        },
    )


def fixer(a, rgb, items, points, valid, K, up):
    import cv2
    import torch
    from threeDFixer.datasets.utils import (
        edge_mask_morph_gradient,
        process_instance_image,
        process_scene_image,
        transform_vertices,
    )
    from threeDFixer.pipelines import ThreeDFixerPipeline
    from threeDFixer.utils import postprocessing_utils

    h, w = rgb.shape[:2]
    corner = K.copy()
    corner[:2, 2] += 0.5
    c2w = np.array(
        [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float32
    )
    # The upstream demo uses this fixed camera in its Z-up world.
    extr = torch.from_numpy(c2w.copy())
    extr[:3, 1:3] *= -1
    intr = torch.from_numpy((np.diag([1 / w, 1 / h, 1]) @ corner).astype(np.float32))
    depth = np.where(valid, points[..., 2], 0).astype(np.float32)
    image = Image.fromarray(rgb)
    depth = torch.from_numpy(depth)
    kt = torch.from_numpy(corner.astype(np.float32))
    cam = torch.from_numpy(c2w)
    packs = []
    skipped = []
    for aid, mask in items:
        mask = (mask & valid).astype(np.uint8)
        if mask.mean() < 0.005 or mask.sum() < 16:
            skipped.append(aid)
            continue
        edge = edge_mask_morph_gradient(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), 2
        )
        cm = (mask > edge).astype(np.float32) + 0.5 * edge.astype(np.float32)
        if np.count_nonzero((cm > 0.8) & (mask > 0)) < 3:
            skipped.append(aid)
            continue
        _, scene_rgba = process_scene_image(image, mask, 518)
        irgb, alpha, ro, rd, colors, rt = process_instance_image(
            image, mask, cm, depth, kt, cam, 518
        )
        pcd = (ro + rd * rt[..., None]).numpy()
        packs.append((aid, torch.cat([irgb, alpha]), scene_rgba, pcd, colors))
    objects = []
    if packs:
        pipe = ThreeDFixerPipeline.from_pretrained(str(a.weights), compile=False)
        pipe.cuda()
        for start in range(0, len(packs), a.chunk):
            batch = packs[start : start + a.chunk]
            out, ct, cs, ft, fs = pipe.run_parallel(
                torch.stack([x[1] for x in batch]).cuda(),
                torch.stack([x[2] for x in batch]).cuda(),
                seed=a.seed,
                extrinsics=extr,
                intrinsics=intr,
                points=[x[3] for x in batch],
                points_mask=[x[4] for x in batch],
                slat_sampler_params={"steps": 15, "cfg_interval": [0.8, 1.0]},
            )
            for j, (aid, *_) in enumerate(batch):
                fn = lambda v, j=j: transform_vertices(
                    v,
                    ops=["scale", "translation", "scale", "translation"],
                    params=[fs[j], ft[j][None], cs[j], ct[j][None]],
                )
                mesh = postprocessing_utils.to_glb(
                    out["gaussian"][j],
                    out["mesh"][j],
                    simplify=0.95,
                    texture_size=1024,
                    transform_fn=fn,
                )
                path = f"object-{start + j:03d}.glb"
                mesh.export(a.output / path)
                objects.append(
                    {
                        "id": aid,
                        "kind": "solid",
                        "path": path,
                        "transform": np.linalg.inv(c2w).tolist(),
                    }
                )
    save(
        a.output / "prediction.json",
        {
            "coordinate_space": "gl_camera_metres",
            "K": K.tolist(),
            "image_size_wh": [w, h],
            "up": up,
            "objects": objects,
            "skipped_input_ids": skipped,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["midi", "3dfixer"])
    for k in ["repo", "weights", "shared", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk", type=int, default=1)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    a.start = time.perf_counter()
    sys.path.insert(0, str(a.repo))
    import random

    import torch

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    data = shared_inputs(a.shared)
    if a.method == "midi":
        midi(a, *data[:2])
    else:
        fixer(a, *data)


if __name__ == "__main__":
    main()
