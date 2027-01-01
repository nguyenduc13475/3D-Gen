"""CPU geometric metrics. Distances are in metres (native metric camera scale)."""

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def load_mesh(path, transform):
    scene = trimesh.load(str(path), force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        mat, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh):
            continue
        m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        m.apply_transform(transform @ mat)
        parts.append(m)
    if not parts:
        raise ValueError(f"No triangles: {path}")
    m = trimesh.util.concatenate(parts)
    if not np.isfinite(m.vertices).all() or not np.isfinite(m.area) or m.area <= 0:
        raise ValueError(f"Invalid mesh: {path}")
    return m


def sample(mesh, n, rng):
    area = mesh.area_faces
    tri = mesh.triangles[rng.choice(len(area), n, p=area / area.sum())]
    uv = rng.random((n, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    return (
        tri[:, 0]
        + uv[:, :1] * (tri[:, 1] - tri[:, 0])
        + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    )


def surface_metrics(pred, gt, n=100000):
    if not gt:
        raise ValueError("Empty ground truth")
    if not pred:
        return {
            "cd_m2": None,
            "fscore_5cm": 0.0,
            "precision_5cm": 0.0,
            "recall_5cm": 0.0,
            "box_iou": 0.0,
        }
    p = sample(trimesh.util.concatenate(pred), n, np.random.default_rng(42))
    q = sample(trimesh.util.concatenate(gt), n, np.random.default_rng(43))
    a = cKDTree(q).query(p, workers=-1)[0]
    b = cKDTree(p).query(q, workers=-1)[0]
    pr = float(np.mean(a <= 0.05))
    re = float(np.mean(b <= 0.05))
    x = np.array([m.bounds for m in pred])
    y = np.array([m.bounds for m in gt])
    intersection = np.maximum(
        np.minimum(x[:, None, 1], y[None, :, 1])
        - np.maximum(x[:, None, 0], y[None, :, 0]),
        0,
    ).prod(-1)
    union = (
        (x[:, 1] - x[:, 0]).prod(-1)[:, None]
        + (y[:, 1] - y[:, 0]).prod(-1)[None, :]
        - intersection
    )
    iou = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )
    i, j = linear_sum_assignment(-iou)
    return {
        "cd_m2": float(np.mean(a * a) + np.mean(b * b)),
        "fscore_5cm": 2 * pr * re / (pr + re) if pr + re else 0.0,
        "precision_5cm": pr,
        "recall_5cm": re,
        "box_iou": float(iou[i, j].sum() / max(len(pred), len(gt))),
    }


def _ray_scene(meshes):
    import open3d as o3d

    ray = o3d.t.geometry.RaycastingScene()
    for m in meshes:
        ray.add_triangles(
            o3d.core.Tensor(np.asarray(m.vertices), dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(np.asarray(m.faces), dtype=o3d.core.Dtype.UInt32),
        )
    return ray


def render_instances(solids, structures, k, shape):
    """CPU first-hit ray casting in GL camera coordinates; 0 is background.

    K uses integer pixel centres (OpenCV convention). Structures occlude but
    have no furniture instance ID. No predicted masks enter evaluation.
    """
    import open3d as o3d

    k = np.asarray(k, dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    h, w = shape
    if not solids:
        return np.zeros(shape, np.int32)
    scene = _ray_scene(list(solids) + list(structures))
    result = np.zeros(shape, np.int32)
    for start in range(0, h, 64):
        end = min(h, start + 64)
        v, u = np.mgrid[start:end, :w]
        uv = np.stack([u, v, np.ones_like(u)], axis=-1)
        direction = (uv @ np.linalg.inv(k).T) * [1, -1, -1]
        rays = np.concatenate([np.zeros_like(direction), direction], axis=-1)
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        ids = hit["geometry_ids"].numpy()
        valid = np.isfinite(hit["t_hit"].numpy()) & (ids < len(solids))
        result[start:end][valid] = ids[valid].astype(np.int32) + 1
    return result


def instance_mask_metrics(pred, gt, n_pred, gt_ids):
    """Mean instance IoU, one-to-one assignment; invisible and missing score 0."""
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError("Mask shape mismatch")
    if np.any(pred < 0) or np.any(pred > n_pred):
        raise ValueError("Invalid predicted instance IDs")
    gt_ids = list(gt_ids)
    if not gt_ids or len(set(gt_ids)) != len(gt_ids) or any(i <= 0 for i in gt_ids):
        raise ValueError("Invalid GT IDs")
    iou = np.zeros((n_pred, len(gt_ids)))
    for i in range(n_pred):
        a = pred == i + 1
        for j, gid in enumerate(gt_ids):
            b = gt == gid
            union = np.count_nonzero(a | b)
            if union:
                iou[i, j] = np.count_nonzero(a & b) / union
    i, j = linear_sum_assignment(-iou)
    return {
        "mask_iou": float(iou[i, j].sum() / max(n_pred, len(gt_ids))),
        "visible_pred_objects": int(np.count_nonzero(np.unique(pred) > 0)),
    }


def contact_metrics(solids, structures=(), n=4096, tol=0.005, *, compute_gap=True, details=False):
    """Sampled nearest-surface gap and penetration, in metres.

    Unknown signed queries are NOT interpreted as zero penetration. CR/MPD
    are conditional on full sign coverage for an object; CR bounds include
    confirmed collisions even when coverage is incomplete. Main comparison
    uses solids only; structures are optional separately reported obstacles.
    """
    import open3d as o3d

    meshes = list(solids) + list(structures)
    N = len(solids)
    queries, points, closed = [], [], []
    for m in meshes:
        m = m.copy()
        m.merge_vertices(merge_tex=True, merge_norm=True)
        m.remove_unreferenced_vertices()
        closed.append(bool(m.is_watertight and m.is_winding_consistent))
        queries.append(_ray_scene([m]))
        points.append(
            o3d.core.Tensor(sample(m, n, np.random.default_rng(44)).astype("float32"))
        )
    gap = np.full(N, np.inf)
    penetration = np.zeros(N)
    known = np.ones(N, dtype=bool)
    for i in range(N):
        for j in range(i + 1, len(meshes)):
            # AABB separation certifies no interior overlap without a signed query.
            disjoint = bool(
                np.any(meshes[i].bounds[1] < meshes[j].bounds[0])
                or np.any(meshes[j].bounds[1] < meshes[i].bounds[0])
            )
            distance = np.inf
            if compute_gap:
                a = queries[j].compute_distance(points[i]).numpy()
                b = queries[i].compute_distance(points[j]).numpy()
                distance = min(float(a.min()), float(b.min()))
            p = 0.0
            if not disjoint:
                if closed[j]:
                    p = max(
                        p,
                        -float(
                            queries[j]
                            .compute_signed_distance(points[i], nsamples=3)
                            .numpy()
                            .min()
                        ),
                    )
                if closed[i]:
                    p = max(
                        p,
                        -float(
                            queries[i]
                            .compute_signed_distance(points[j], nsamples=3)
                            .numpy()
                            .min()
                        ),
                    )
            pair_known = disjoint or (closed[i] and closed[j])
            for k in (i, j) if j < N else (i,):
                gap[k] = min(gap[k], distance)
                penetration[k] = max(penetration[k], p)
                known[k] &= pair_known
    finite = np.isfinite(gap)
    # A confirmed penetration has no positive gap even when the unsigned
    # samples do not land exactly on the intersection curve.
    if compute_gap:
        gap[penetration > 0] = 0.0
    confirmed = penetration > tol

    def mean_or_none(x):
        return float(np.mean(x)) if len(x) else None

    result = {
        "sampled_collision_rate": mean_or_none(confirmed[known]),
        "mpd_m": mean_or_none(penetration[known]),
        "nearest_surface_gap_m": mean_or_none(gap[finite]),
        "cr_lower_bound": mean_or_none(confirmed),
        "cr_upper_bound": mean_or_none(confirmed | ~known),
        "mpd_lower_bound_m": mean_or_none(penetration),
        "signed_mesh_fraction": mean_or_none(closed[:N]),
        "collision_valid_objects": int(known.sum()),
        "collision_coverage": mean_or_none(known),
        "gap_valid_objects": int(finite.sum()),
    }

    if details:
        result["known"] = known.tolist()
        result["penetration_m"] = penetration.tolist()
    return result
