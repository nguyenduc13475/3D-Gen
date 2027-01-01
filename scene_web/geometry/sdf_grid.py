"""Sample a triangle-mesh signed distance field on a regular CUDA grid.

Grid values are indexed as sdf[x, y, z] in the selected AABB/OBB basis.
"""

import numpy as np
import warp as wp


@wp.kernel
def _sample_signed_distances(
    mesh_id: wp.uint64,
    origin: wp.vec3,
    pitch: float,
    use_winding: int,
    result: wp.array3d(dtype=wp.float32),
):
    x, y, z = wp.tid()
    p = origin + pitch * wp.vec3(float(x), float(y), float(z))

    # The proxy is normalized to approximately unit radius.
    # 1e6 is far beyond its extent and ensures closest-point queries succeed.
    if use_winding != 0:
        hit = wp.mesh_query_point_sign_winding_number(mesh_id, p, 1.0e6)
    else:
        hit = wp.mesh_query_point(mesh_id, p, 1.0e6)

    if hit.result:
        closest = wp.mesh_eval_position(mesh_id, hit.face, hit.u, hit.v)
        d = wp.length(p - closest)
        if hit.sign < 0.0:
            d = -d
        result[x, y, z] = d
    else:
        # Sentinel checked on the host after the kernel finishes.
        result[x, y, z] = 1.0e6


def _choose_grid_axes(verts, pitch, padding):
    """Choose an OBB only if its padded voxel count beats the local AABB."""
    import open3d as o3d

    axes = np.eye(3, dtype=np.float64)
    vertices = verts.astype(np.float64)
    try:
        cloud = o3d.core.Tensor(vertices)
        box = o3d.t.geometry.OrientedBoundingBox.create_from_points(
            cloud, method=o3d.t.geometry.MethodOBBCreate.MINIMAL_APPROX
        )
        candidate = np.asarray(box.rotation.numpy(), dtype=np.float64)
        if not np.isfinite(candidate).all() or not np.allclose(
            candidate.T @ candidate, axes, atol=1e-5
        ):
            return axes
        # Ensure a proper rotation, even for an otherwise valid reflected basis.
        if np.linalg.det(candidate) < 0:
            candidate[:, 2] *= -1

        def grid_point_count(lo, hi):
            lower = np.floor(lo / pitch) - padding
            upper = np.ceil(hi / pitch) + padding
            return int(np.prod((upper - lower + 1).astype(np.int64)))

        center = box.center.numpy() @ candidate
        half_extent = box.extent.numpy() / 2
        obb_count = grid_point_count(center - half_extent, center + half_extent)
        aabb_count = grid_point_count(vertices.min(0), vertices.max(0))
        if obb_count < aabb_count:
            return candidate
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        # Degenerate geometry may not admit a usable OBB.
        pass
    return axes


def build_sdf_grid(mesh, pitch, padding=2):
    """Return (float32 xyz SDF, OBB-space origin, local OBB axes).

    Every grid point is queried against actual triangles with a GPU BVH.
    Winding-number classification is reserved for non-watertight proxies.
    """
    if not wp.is_cuda_available():
        raise RuntimeError("CUDA required for Warp SDF")
    pitch = float(pitch)
    padding = int(padding)
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Invalid SDF pitch")

    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Expected triangular mesh")
    if not len(verts) or not len(faces) or not np.isfinite(verts).all():
        raise ValueError("Invalid CUDA SDF mesh")

    # Grid coordinates are OBB-local. The mesh remains in the original
    # normalized local coordinates everywhere outside this CUDA query.
    axes = _choose_grid_axes(verts, pitch, padding)
    aligned = np.ascontiguousarray(verts.astype(np.float64) @ axes, dtype=np.float32)
    lo = aligned.min(axis=0).astype(np.float64)
    hi = aligned.max(axis=0).astype(np.float64)
    lower = np.floor(lo / pitch).astype(np.int64) - padding
    upper = np.ceil(hi / pitch).astype(np.int64) + padding

    grid_origin = lower * pitch
    shape = tuple((upper - lower + 1).tolist())
    wp.init()
    device = "cuda:0"
    use_winding = not mesh.is_watertight
    mesh_gpu = wp.Mesh(
        points=wp.array(aligned, dtype=wp.vec3, device=device),
        indices=wp.array(faces.ravel(), dtype=wp.int32, device=device),
        support_winding_number=use_winding,
    )
    out = wp.empty(shape, dtype=wp.float32, device=device)
    wp.launch(
        kernel=_sample_signed_distances,
        dim=shape,
        inputs=[
            mesh_gpu.id,
            wp.vec3(*grid_origin.astype(np.float32)),
            pitch,
            int(use_winding),
        ],
        outputs=[out],
        device=device,
    )
    wp.synchronize_device(device)
    sdf = out.numpy()
    if not np.isfinite(sdf).all() or np.any(sdf == 1.0e6):
        raise RuntimeError("Warp SDF query failed")
    # Thin/open sheets may have no negative lattice centre. Preserve the
    # object and let existing contact/gate diagnostics handle such cases.
    return sdf, grid_origin, axes
