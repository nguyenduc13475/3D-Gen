"""Export committed poses and evaluate the final scene."""

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from scene_web.assembly.asset_bundle import bundle
from scene_web.assembly.placement_problem import PlacementProblem
from scene_web.assembly.scene_context import SceneContext
from scene_web.common.constants import DEFAULT_DEPTH_TOLERANCE
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.geometry.geometry_math import as_float_tensor, pose_for_normalized_mesh
from scene_web.geometry.mesh_io import add_camera
from scene_web.geometry.scene_rendering import save_scene_preview


@torch.no_grad()
def sampled_penetration(ev, state, i):
    """Reuse the optimizer's collision queries with the final scene fixed."""
    problem = PlacementProblem(ev, state, i, "cuda")
    pose = state["poses"][i]
    batch = {
        "matrix": as_float_tensor(pose["matrix"], "cuda")[None],
        "scale": as_float_tensor([pose["scale"]], "cuda"),
    }
    return float(problem.max_penetration(batch)[0])


def load_export_proxies(ev, emit):
    """Reuse the normalized collision proxy; color it once for all layouts."""
    from scipy.spatial import cKDTree

    from scene_web.geometry.geometry_preparation import simplify_collision_mesh
    from scene_web.web.viewer_mesh import vertex_colors

    proxies = []
    for i, asset in enumerate(ev.assets):
        parts = ev.meshes[i]
        with np.load(ev.geometry_path(i)) as data:
            if "faces" in data:
                proxy = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
            else:
                # Older checkpoints only saved proxy vertices, not topology.
                emit(f"Legacy proxy rebuild: {asset['id']}")
                merged = trimesh.util.concatenate(
                    [trimesh.Trimesh(m.vertices, m.faces, process=False) for m in parts]
                )
                proxy = simplify_collision_mesh(merged, target_faces=15000)
        vertices = np.concatenate([np.asarray(m.vertices) for m in parts])
        colors = np.concatenate([vertex_colors(m) for m in parts])
        nearest = cKDTree(vertices).query(proxy.vertices)[1]
        proxy.visual.vertex_colors = colors[nearest]
        proxy.metadata.update(asset_id=asset["id"], name=asset["name"], instance=i)
        proxies.append(proxy)
    return proxies


def export(ev, state, path, camera, proxies):
    scene = trimesh.Scene()
    world = np.asarray(camera["camera_to_world"])
    for i, active in enumerate(state["active"]):
        if not active:
            continue
        asset = ev.assets[i]
        name = "asset_" + asset["id"]
        # Proxy vertices are already normalized; do NOT apply normalization twice.
        scene.add_geometry(
            proxies[i],
            transform=world @ np.asarray(state["poses"][i]["matrix"]),
            node_name=name,
            geom_name=name,
        )
    if len(scene.geometry):
        glb = scene.export(file_type="glb")
    else:
        import struct

        tree = json.dumps(
            {"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "scene": 0}
        ).encode()
        tree += b" " * ((-len(tree)) % 4)
        glb = (
            struct.pack("<4sIII4s", b"glTF", 2, 20 + len(tree), len(tree), b"JSON")
            + tree
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(add_camera(glb, camera))
    tmp.replace(path)


def mask_metrics(ev, visibility):
    buffers, visible = visibility
    rows = []
    depth_threshold = ev.depth * (
        1 - ev.spec["options"].get("depth_tolerance", DEFAULT_DEPTH_TOLERANCE)
    )
    for i in range(len(ev.assets)):
        seen = visible[i]
        target = ev.masks[i]
        z = buffers[i]
        valid = np.isfinite(z) & ev.depth_valid
        spill_valid = valid & seen & ~target
        overlap = seen & target & valid
        intersection = (seen & target).sum()
        rows.append(
            {
                "asset": i,
                "iou": float(intersection / max((seen | target).sum(), 1)),
                "recall": float(intersection / max(target.sum(), 1)),
                "front_spill": float(
                    ((z < depth_threshold) & spill_valid).sum()
                    / max(int((valid & seen).sum()), 1)
                ),
                "depth_error": float(
                    np.mean(abs(z[overlap] - ev.depth[overlap]) / ev.depth[overlap])
                )
                if overlap.any()
                else 1.0,
                "visible_pixels": int(seen.sum()),
                "depth_pixels": int(valid.sum()),
            }
        )
    return rows


def finalize(spec, emit):
    """Export exactly the committed placements. No pose search, closure or rollback."""
    folder = Path(spec["directory"])
    ev = SceneContext(spec)
    opts = spec["options"]
    benchmark = benchmark_enabled()
    n = len(ev.assets)
    state = {
        "active": [True] * n,
        "poses": [a["normalized_pose"] for a in ev.assets],
    }
    placed = json.loads((folder / "placed-state.json").read_text())
    for i, a in enumerate(ev.assets):
        if a.get("kind") != "plane":
            state["poses"][i] = pose_for_normalized_mesh(
                placed[a["id"]],
                a["normalization_centre"],
                a["normalization_radius"],
            )
    events = json.loads((folder / "sequential-debug.json").read_text())
    index = {a["id"]: i for i, a in enumerate(ev.assets)}
    before = dict(state, poses=list(state["poses"]))
    attempts = []
    latest = {e["id"]: e for e in events}
    for event in latest.values():
        if (
            event["id"] not in index
            or event.get("kind") == "plane"
            or not event.get("accepted")
        ):
            continue
        i = index[event["id"]]
        before["poses"][i] = event["initial_pose"]
        for attempt in event.get("stages", []):
            if attempt.get("stage") != "joint_optimization":
                continue
            attempts.append(dict(attempt, asset=i))
    W = np.asarray(
        json.loads((folder / "scene-frame.json").read_text())["camera_to_world"]
    )
    camera = {
        "camera_to_world": W.tolist(),
        "K": ev.k.tolist(),
        "image_size_wh": list(ev.size),
        "near": ev.near,
        "far": ev.far,
        "projection": ev.proj.tolist(),
    }
    sam3d = dict(state, poses=[a["normalized_pose"] for a in ev.assets])
    coarse_metrics = []
    metrics = []
    worst = 0.0
    if not benchmark:
        proxies = load_export_proxies(ev, emit)
        export(ev, sam3d, folder / "sam3d.glb", camera, proxies)
        from scene_web.assembly.watch import enabled

        if enabled():
            try:
                save_scene_preview(ev, sam3d, folder / "sam3d.png")
            except Exception as exc:
                emit(f"SAM 3D report preview unavailable: {type(exc).__name__}: {exc}")
        coarse_metrics = mask_metrics(ev, ev.visibility(before))
        export(ev, before, folder / "layout.glb", camera, proxies)
        save_scene_preview(ev, before, folder / "layout.png")
        visibility = ev.visibility(state)
        metrics = mask_metrics(ev, visibility)
        np.savez_compressed(
            folder / "predicted_masks.npz",
            masks=np.stack([visibility[1][i] for i in range(n)]),
        )
        del visibility
        export(ev, state, folder / "scene.glb", camera, proxies)
        save_scene_preview(ev, state, folder / "preview.png")
        save_json(
            folder / "proxy-export.json",
            {
                "geometry": "normalized collision proxy with vertex colors",
                "target_faces_per_object": 15000,
                "asset_ids": [a["id"] for a in ev.assets],
                "faces": [len(p.faces) for p in proxies],
                "layouts": {
                    name: {
                        "asset_" + a["id"]: (
                            W @ np.asarray(layout["poses"][i]["matrix"])
                        ).tolist()
                        for i, a in enumerate(ev.assets)
                        if layout["active"][i]
                    }
                    for name, layout in (
                        ("sam3d.glb", sam3d),
                        ("layout.glb", before),
                        ("scene.glb", state),
                    )
                },
            },
        )
    rows = []
    for i, a in enumerate(ev.assets):
        m = np.asarray(state["poses"][i]["matrix"])
        flags = []
        event = latest.get(a["id"], {})
        scale = state["poses"][i]["scale"]
        if a.get("kind") != "plane":
            if not benchmark:
                penetration = sampled_penetration(ev, state, i)
                worst = max(worst, penetration)
                if penetration > 0.01 * scale:
                    flags.append("unresolved_collision")
            flags.extend(event.get("warnings", []))
        if not benchmark and metrics[i]["iou"] < 0.3:
            flags.append("weak_image_fit")
        original = m @ np.asarray(a["normalization"])
        rows.append(
            {
                "id": a["id"],
                "name": a["name"],
                "instance": i,
                "optimizer_result": event.get("chosen"),
                "flags": flags,
                "status": "needs_review" if flags else "placed",
                "transform_normalized": m.tolist(),
                "transform_original": original.tolist(),
                "transform_world": (W @ original).tolist(),
                "warnings": a.get("warnings", []),
            }
        )
    if not benchmark:
        save_json(
            folder / "pose-stages.json",
            {
                "sam3d": sam3d,
                "reference": before,
                "final": state,
                "frozen_assets": list(range(n)),
                "optimized_assets": [],
                "policy": "export_only",
            },
        )
        save_json(
            folder / "physics-debug.json",
            {
                "backend": "Single-start GD / bounded axial auto-scale",
                "attempts": attempts,
            },
        )
        save_json(folder / "history.json", events)
    report = {
        "algorithm": "sequential-two-pass-mast3r-v2",
        "excluded_objects": [
            {"id": e["id"], "reason": e.get("reason")}
            for e in latest.values()
            if e.get("kind") != "plane" and not e.get("accepted")
        ],
        "objects": rows,
        "settings": opts,
        "contact_evidence": [
            e for e in ev.contact_evidence if e["a"] in index and e["b"] in index
        ],
        "insertion_order": json.loads((folder / "initialization.json").read_text())[
            "order"
        ],
        "committed_order": [
            e["id"] for e in events if e.get("kind") != "plane" and e.get("accepted")
        ],
        "metrics": {
            "coarse": coarse_metrics,
            "final": metrics,
            "max_sampled_penetration": worst,
            "export_mode": "benchmark_minimal" if benchmark else "full_report",
        },
        **camera,
        "coordinate_space": "world: gravity -Y; evaluation poses: GL camera",
        "segmentation": json.loads((folder / "segmentation.json").read_text()),
        "external_api_calls": 0,
        "physical_model": "GD with pixel reprojection and axial depth, bounded axial auto-scale and clearance-band SDF collision losses, plus contact and gravity guidance. No mechanical equilibrium certificate.",
        "quality_pass": not any(r["flags"] for r in rows),
    }
    save_json(folder / "report.json", report)
    if not benchmark:
        bundle(folder)
    emit("Exported frozen placements; no global optimization")
