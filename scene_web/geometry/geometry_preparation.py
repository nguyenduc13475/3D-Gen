"""Prepare normalized meshes, surface samples and SDFs."""

import json
import time
from pathlib import Path

import numpy as np

from scene_web.common.constants import (
    SDF_BASE_RESOLUTION,
    SDF_MAX_RESOLUTION,
    SDF_MIN_RESOLUTION,
    SDF_REFERENCE_IMAGE_FRACTION,
)
from scene_web.geometry.geometry_math import pose_for_normalized_mesh
from scene_web.geometry.mesh_io import load_mesh_parts
from scene_web.observations import prepare_render_observations


def simplify_collision_mesh(mesh, target_faces=15000):
    if len(mesh.faces) <= target_faces:
        return mesh

    import open3d as o3d
    import trimesh

    source = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )

    reduced = source.simplify_quadric_decimation(
        target_number_of_triangles=target_faces,
        maximum_error=float("inf"),
        boundary_weight=1.0,
    )

    vertices = np.asarray(reduced.vertices).copy()
    faces = np.asarray(reduced.triangles).copy()

    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Proxy decimation produced invalid geometry")

    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def mesh_normalization(parts):
    """Return the AABB centre, enclosing radius and normalization matrix."""
    if not parts or any(not len(m.faces) for m in parts):
        raise ValueError("Asset contains empty geometry")
    verts = np.concatenate([m.vertices for m in parts])
    centre = (verts.min(0) + verts.max(0)) / 2
    radius = float(np.linalg.norm(verts - centre, axis=1).max())
    if not np.isfinite(radius) or radius < 1e-9:
        raise ValueError("Invalid/degenerate mesh")
    norm = np.eye(4)
    norm[:3, :3] /= radius
    norm[:3, 3] = -centre / radius
    return centre, radius, norm


def sample_mesh_surface(mesh, rng, count=4096):
    """Sample uniformly by surface area."""
    areas = mesh.area_faces
    total_area = float(areas.sum())

    if not np.isfinite(total_area) or total_area <= 0:
        raise ValueError("Invalid mesh surface area")

    ids = rng.choice(len(areas), count, p=areas / total_area)

    bary = rng.random((count, 2))
    flip = bary.sum(1) > 1
    bary[flip] = 1 - bary[flip]

    # Gather only selected triangles, not the entire
    # expanded triangle coordinate array.
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[ids]]

    points = (
        tri[:, 0]
        + bary[:, :1] * (tri[:, 1] - tri[:, 0])
        + bary[:, 1:] * (tri[:, 2] - tri[:, 0])
    )

    return points


def sdf_resolution(mask):
    """Allocate SDF resolution by longest visible bbox side / image side."""
    h, w = mask.shape
    rows = np.flatnonzero(np.any(mask, axis=1))
    cols = np.flatnonzero(np.any(mask, axis=0))
    if not len(rows) or not len(cols):
        return SDF_BASE_RESOLUTION
    fraction = max(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1) / max(h, w)
    return int(
        np.clip(
            np.ceil(SDF_BASE_RESOLUTION * fraction / SDF_REFERENCE_IMAGE_FRACTION),
            SDF_MIN_RESOLUTION,
            SDF_MAX_RESOLUTION,
        )
    )


def prepare_geometry(spec, emit):
    import trimesh

    from scene_web.assembly.sdf_query import sample_interior
    from scene_web.common.constants import DEFAULT_JOINT_VOLUME_SAMPLES
    from scene_web.geometry.sdf_grid import build_sdf_grid

    folder = Path(spec["directory"])
    rng = np.random.default_rng(spec["options"]["seed"])
    (w, h), render_size, depth, valid_depth, k = prepare_render_observations(spec)
    near = max(float(np.percentile(depth[valid_depth], 1)) * 0.01, 1e-5)
    far = max(float(depth[valid_depth].max()) * 12, near * 100)
    gravity = json.loads((folder / "scene-frame.json").read_text())["gravity"]
    # Preserve small masks when reducing the native observation resolution.
    import torch
    import torch.nn.functional as F

    with np.load(folder / "auto-masks.npz") as data:
        masks = data["masks"]
    if len(masks) != len(spec["assets"]):
        raise ValueError("Mask/mesh identity mismatch")
    resized = np.stack(
        [
            F.adaptive_max_pool2d(
                torch.as_tensor(mask, dtype=torch.float32)[None, None],
                render_size[::-1],
            )[0, 0].numpy()
            > 0
            for mask in masks
        ]
    )
    np.savez_compressed(folder / "instances.npz", masks=resized)
    assets = []
    for asset_index, a in enumerate(spec["assets"]):
        asset_start = time.perf_counter()
        emit(f"Prepare asset: {a['name']} (load)")
        parts = load_mesh_parts(folder / f"{a['id']}.glb")
        centre, radius, norm = mesh_normalization(parts)
        a = dict(
            a,
            normalization=norm.tolist(),
            normalization_centre=centre.tolist(),
            normalization_radius=radius,
        )
        for m in parts:
            material = getattr(m.visual, "material", None)
            if getattr(material, "alphaMode", None) == "BLEND":
                raise ValueError(
                    f"{a['name']}: translucent BLEND needs a transparency renderer; export opaque/MASK"
                )
            m.apply_transform(norm)
        merged = trimesh.util.concatenate(
            [trimesh.Trimesh(m.vertices, m.faces, process=False) for m in parts]
        )
        proxy_start = time.perf_counter()
        emit(f"Prepare asset: {a['name']} (simplify; {len(merged.faces)} triangles)")

        proxy = simplify_collision_mesh(merged, target_faces=15000)

        emit(
            f"Prepare asset: {a['name']} proxy ready: "
            f"{len(merged.faces)} -> {len(proxy.faces)} triangles; "
            f"{time.perf_counter() - proxy_start:.2f}s"
        )

        points = sample_mesh_surface(merged, rng)

        # Keep isotropic voxels; allocate resolution from native mask extent.
        resolution = sdf_resolution(masks[asset_index])
        pitch = 2.15 / resolution
        a["sdf_resolution"] = resolution
        emit(
            f"Prepare asset: {a['name']} (CUDA triangle SDF; "
            f"resolution={resolution}, pitch={pitch:.6f}; {len(proxy.faces)} triangles)"
        )
        sdf_start = time.perf_counter()
        sdf, origin, sdf_axes = build_sdf_grid(proxy, pitch)
        emit(
            f"Prepare asset: {a['name']} CUDA SDF ready: "
            f"{tuple(sdf.shape)}; {time.perf_counter() - sdf_start:.2f}s"
        )

        warnings = []
        a.pop("sdf_repair", None)

        if not proxy.is_watertight:
            warnings.append(
                "Non-watertight collision mesh: SDF signs may be unreliable"
            )

        interior, volume = sample_interior(
            {"sdf": sdf, "origin": origin, "pitch": pitch, "sdf_axes": sdf_axes},
            int(
                spec["options"].get(
                    "joint_volume_samples", DEFAULT_JOINT_VOLUME_SAMPLES
                )
            ),
            int(spec["options"]["seed"]) + len(assets),
        )
        np.savez_compressed(
            folder / f"{a['id']}-geometry.npz",
            interior=interior,
            volume=volume,
            points=points,
            sdf=sdf,
            origin=origin,
            pitch=pitch,
            sdf_axes=sdf_axes,
            bounds=merged.bounds,
            vertices=np.asarray(proxy.vertices),
            faces=np.asarray(proxy.faces, dtype=np.int32),
        )
        a["normalized_pose"] = pose_for_normalized_mesh(
            a["initial_pose"], centre, radius
        )
        a["warnings"] = warnings
        assets.append(a)
        emit(
            f"Prepare asset complete: {a['name']}; {time.perf_counter() - asset_start:.2f}s"
        )
    meta = {
        "assets": assets,
        "size": list(render_size),
        "original_size": [w, h],
        "K": k.tolist(),
        "near": near,
        "far": far,
        "gravity": gravity,
        "coordinate_space": "GL reference camera: x right, y up, z backward",
    }
    (folder / "geometry.json").write_text(json.dumps(meta, indent=2))
