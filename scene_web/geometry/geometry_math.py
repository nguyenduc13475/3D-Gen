"""Camera geometry and batched CUDA similarity registration."""

import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def as_float_tensor(x, device):
    import torch

    return torch.as_tensor(x, dtype=torch.float32, device=device)


def transform_points(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def resize_intrinsics(k, old_wh, new_wh):
    sx, sy = np.asarray(new_wh, float) / np.asarray(old_wh, float)
    a = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    return a @ k


def intrinsics_to_gl_projection(k, width, height, near, far):
    """OpenGL camera to clip space, using zero-skew intrinsics."""
    if k[0, 1] != 0 or k[1, 0] != 0:
        raise ValueError("Non-zero camera skew is not supported")
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2] + 0.5, k[1, 2] + 0.5
    return np.array(
        [
            [2 * fx / width, 0, 1 - 2 * cx / width, 0],
            [0, 2 * fy / height, 2 * cy / height - 1, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def transform_points_tensor(points, matrix):
    """Transform tensor points (..., N, 3) with batched affine matrices."""
    return points @ matrix[..., :3, :3].transpose(-1, -2) + matrix[..., None, :3, 3]


def camera_rays(uv, k):
    """OpenCV camera rays with axial component z = 1."""
    uv = np.asarray(uv)
    pixels = np.concatenate((uv, np.ones(uv.shape[:-1] + (1,))), axis=-1)
    return pixels @ np.linalg.inv(k).T


def fit_similarity_umeyama(x, y, weights, *, return_components=False, fixed_scale=None):
    """Batched weighted Umeyama: (B,N,3), (B,N,3), (B,N)."""
    import torch

    weights = weights / weights.sum(dim=-1, keepdim=True)
    mx = (weights[..., None] * x).sum(dim=1)
    my = (weights[..., None] * y).sum(dim=1)
    a, b = x - mx[:, None, :], y - my[:, None, :]
    covariance = (b * weights[..., None]).transpose(-1, -2) @ a

    u, singular, vt = torch.linalg.svd(covariance)
    sign = torch.ones_like(singular)
    sign[:, -1] = torch.where(torch.linalg.det(u @ vt) < 0, -1.0, 1.0)
    rotation = (u * sign[:, None, :]) @ vt
    variance = (weights * a.square().sum(dim=-1)).sum(dim=-1)
    scale = (singular * sign).sum(dim=-1) / variance.clamp_min(1e-15)
    if fixed_scale is not None:
        scale = torch.full_like(scale, float(fixed_scale))
    linear = scale[:, None, None] * rotation
    translation = my - (linear @ mx[..., None]).squeeze(-1)
    matrix = torch.eye(4, dtype=x.dtype, device=x.device).repeat(len(x), 1, 1)
    matrix[:, :3, :3] = linear
    matrix[:, :3, 3] = translation
    valid = (
        (scale > 1e-8) & (variance > 1e-15) & torch.isfinite(matrix).all(dim=(-2, -1))
    )
    if return_components:
        return matrix, valid, translation, rotation, scale
    return matrix, valid


def _triangle_ok(points):
    """Batched triangle quality for (B,3,3) samples."""
    import torch

    a = points[:, 1] - points[:, 0]
    b = points[:, 2] - points[:, 0]
    double_area = torch.linalg.vector_norm(torch.linalg.cross(a, b), dim=-1)
    squared_extent = torch.maximum(a.square().sum(-1), b.square().sum(-1))
    return double_area > 0.025 * squared_extent.clamp_min(1e-14)


def estimate_similarity_ransac(
    x, y, uv, weights, k, seed, iterations=1600, *, device="cuda", fixed_scale=None
):
    """Fit local points x to observed CV points y, with pixel reprojection checks."""
    import torch

    if len(x) < 12 or iterations <= 0:
        return None
    device = torch.device(device)
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        x, y, uv, weights, k = (
            torch.as_tensor(v, dtype=torch.float32, device=device)
            for v in (x, y, uv, weights, k)
        )
        if not bool(
            torch.isfinite(k).all()
            & (k[0, 0] > 0)
            & (k[1, 1] > 0)
            & (k[0, 1] == 0)
            & (k[1, 0] == 0)
        ):
            raise ValueError("Invalid or non-zero-skew camera intrinsics")
        if not bool(
            torch.isfinite(x).all()
            & torch.isfinite(y).all()
            & torch.isfinite(uv).all()
            & torch.isfinite(weights).all()
        ):
            return None

        # Balance total weight per occupied cell by its mean confidence.
        lo = uv.amin(dim=0)
        span = (uv.amax(dim=0) - lo).clamp_min(1)
        cells = (((uv - lo) / span * 8).long()).clamp(0, 7)
        cell_ids = cells[:, 0] * 8 + cells[:, 1]
        counts = torch.bincount(cell_ids, minlength=64)
        w = weights.clamp_min(1e-8) / counts[cell_ids]
        w = w / w.sum()

        q = torch.quantile(y, y.new_tensor([0.1, 0.9]), dim=0)
        extent = torch.linalg.vector_norm(q[1] - q[0]).clamp_min(1e-6)
        tau = torch.maximum(0.08 * extent, 0.04 * y[:, 2])
        pixel_tau = (0.03 * torch.linalg.vector_norm(span)).clamp_min(8.0)

        def assess(matrix):
            predicted = transform_points_tensor(x, matrix)
            z = predicted[..., 2]
            safe_z = z.clamp_min(1e-10)
            projected = torch.stack(
                (
                    k[0, 0] * predicted[..., 0] / safe_z + k[0, 2],
                    k[1, 1] * predicted[..., 1] / safe_z + k[1, 2],
                ),
                dim=-1,
            )
            # For z <= 0 the mask excludes the correspondence.
            error = torch.linalg.vector_norm(predicted - y, dim=-1) / tau
            pe = torch.linalg.vector_norm(projected - uv, dim=-1) / pixel_tau
            inside = (error < 1) & (pe < 1) & (z > 0)
            contribution = w * (1 - error).clamp_min(0) * (1 - pe).clamp_min(0)
            score = torch.where(inside, contribution, 0.0).sum(dim=-1)
            return score, inside, error

        # Independent weighted draws, without replacement within each row.
        rng = torch.Generator(device=device).manual_seed(int(seed))
        ids = torch.multinomial(
            w.expand(iterations, -1), 3, replacement=False, generator=rng
        )
        sx, sy = x[ids], y[ids]
        good_triangle = _triangle_ok(sx) & _triangle_ok(sy)
        matrices, valid, translations, rotations, scales = fit_similarity_umeyama(
            sx, sy, w[ids], return_components=True, fixed_scale=fixed_scale
        )
        valid = valid & good_triangle
        scores, masks, errors = assess(matrices)
        eligible = valid & (masks.sum(dim=-1) >= 12) & torch.isfinite(scores)
        scores = scores.masked_fill(~eligible, -torch.inf)
        best_id = scores.argmax()
        if not bool(eligible[best_id]):
            return None
        score = scores[best_id]
        matrix = matrices[best_id]
        translation = translations[best_id]
        rotation = rotations[best_id]
        scale = scales[best_id]
        inside = masks[best_id].clone()
        error = errors[best_id].clone()
        # Release the full hypothesis buffers before iterative refinement.
        del (
            scores,
            masks,
            errors,
            matrices,
            eligible,
            sx,
            sy,
            ids,
            translations,
            rotations,
            scales,
        )

        for _ in range(4):
            refined, valid, rt, rr, rs = fit_similarity_umeyama(
                x[inside][None],
                y[inside][None],
                (w[inside] / error[inside].clamp_min(0.1))[None],
                return_components=True,
                fixed_scale=fixed_scale,
            )
            if not bool(valid[0]):
                break
            new_score, new_inside, new_error = assess(refined)
            if bool((new_inside[0].sum() < 12) | (new_score[0] < score)):
                break
            score, matrix = new_score[0], refined[0]
            translation, rotation, scale = rt[0], rr[0], rs[0]
            inside, error = new_inside[0], new_error[0]

        coverage = torch.bincount(cell_ids[inside], minlength=64).count_nonzero()
        ratio = w[inside].sum()
        if bool(ratio < 0.10):
            return None
        return {
            "matrix_cv": matrix.cpu().tolist(),
            "translation_cv": translation.cpu().tolist(),
            "rotation_cv": rotation.cpu().tolist(),
            "scale": float(scale),
            "support": float(score),
            "inliers": int(inside.sum()),
            "cells": int(coverage),
            "weighted_inlier_ratio": float(ratio),
            "median_relative_error": float(torch.quantile(error[inside], 0.5)),
            "inlier_indices": torch.where(inside)[0].cpu().tolist(),
            "inlier_weights": (w[inside] / w[inside].sum()).cpu().tolist(),
        }


def make_similarity_pose(translation, rotation, scale):
    """JSON-ready absolute Sim(3) pose, created from its components."""
    t = np.asarray(translation, dtype=float)
    r = np.asarray(rotation, dtype=float)
    s = float(scale)
    matrix = np.eye(4)
    matrix[:3, :3] = s * r
    matrix[:3, 3] = t
    return {
        "translation": t.tolist(),
        "rotation": r.tolist(),
        "scale": s,
        "matrix": matrix.tolist(),
    }


def pose_for_normalized_mesh(pose, centre, radius):
    """Original mesh -> normalized mesh coordinates: p = centre + radius*q."""
    r = np.asarray(pose["rotation"])
    s = pose["scale"]
    t = np.asarray(pose["translation"]) + s * (r @ np.asarray(centre))
    return make_similarity_pose(t, r, s * radius)


def pose_for_original_mesh(pose, centre, radius):
    """Normalized mesh -> original mesh coordinates."""
    r = np.asarray(pose["rotation"])
    s = pose["scale"] / radius
    t = np.asarray(pose["translation"]) - s * (r @ np.asarray(centre))
    return make_similarity_pose(t, r, s)


def relative_parameters_to_pose(
    theta, base_translation, base_rotation, base_scale, *, scale_limit=0.0
):
    """Batched coupled pose; all outputs preserve autograd."""
    import torch

    x, y, z = theta[:, 3:6].unbind(-1)
    o = torch.zeros_like(x)
    skew = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 3, 3)
    rotation = torch.matrix_exp(skew) @ base_rotation
    if theta.shape[-1] != 6:
        raise ValueError("Expected 6 rigid pose parameters")
    translation = base_translation + theta[:, :3] * base_scale
    if scale_limit:
        # GL camera looks along -Z; the signs cancel in the depth ratio.
        ratio = translation[:, 2] / base_translation[2].clamp_max(-1e-6)
        scale = base_scale * ratio.clamp(1.0 - scale_limit, 1.0 + scale_limit)
    else:
        scale = theta.new_full((len(theta),), float(base_scale))
    linear = scale[:, None, None] * rotation
    bottom = theta.new_tensor([0, 0, 0, 1]).expand(len(theta), 1, 4)
    matrix = torch.cat([torch.cat([linear, translation[:, :, None]], -1), bottom], -2)
    return {
        "matrix": matrix,
        "translation": translation,
        "rotation": rotation,
        "scale": scale,
    }
