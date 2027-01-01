"""Fit structural planes from observed geometry and trim Manhattan rectangles."""

from itertools import combinations

import numpy as np

from scene_web.common.constants import SURFACE_NAMES
from scene_web.geometry.geometry_math import camera_rays
from scene_web.reconstruction.room_frame import (
    estimate_up,
    regularize_room,
)

MIN_PLANE_SAMPLES = 40


def extract(points, normals, valid, k, occupied, semantic, debug=None):
    """Estimate structural planes from MoGe points and normals."""

    planes = []
    claimed = np.asarray(occupied, bool).copy()

    # OpenCV -> OpenGL.
    xyz = points * [1, -1, -1]

    # Camera rays are needed for plane trimming.
    yy, xx = np.indices(valid.shape)
    uv = np.stack((xx, yy), axis=-1)
    rays = camera_rays(uv, k) * [1, -1, -1]

    depth = np.where(valid, points[..., 2], 0)
    normal_valid = (
        valid & np.isfinite(normals).all(axis=-1) & np.any(normals != 0, axis=-1)
    )

    for kind in SURFACE_NAMES:
        instances = semantic.get(kind, [])
        order = sorted(range(len(instances)), key=lambda i: -int(instances[i].sum()))

        for instance in order:
            region = np.asarray(instances[instance], bool) & ~claimed
            pixels = int(region.sum())

            if pixels < MIN_PLANE_SAMPLES:
                if debug is not None:
                    debug.plane_attempt(
                        kind, instance, "insufficient_semantic_pixels", pixels
                    )
                continue

            cloud = xyz[region & valid]
            directions = normals[region & normal_valid]
            if len(cloud) < MIN_PLANE_SAMPLES or len(directions) < MIN_PLANE_SAMPLES:
                if debug is not None:
                    debug.plane_attempt(kind, instance, "insufficient_geometry", pixels)
                continue

            n = np.median(directions, axis=0) * [1, -1, -1]
            length = np.linalg.norm(n)
            if length < 1e-8:
                if debug is not None:
                    debug.plane_attempt(kind, instance, "degenerate_normal", pixels)
                continue
            n /= length
            if n @ cloud.mean(axis=0) > 0:
                n = -n

            planes.append(
                {
                    "kind": kind,
                    "mask": region,
                    "normal": n,
                    "cloud": cloud,
                }
            )

            claimed |= region

            if debug is not None:
                debug.plane_attempt(kind, instance, "accepted", pixels)

    up, source, gravity_confidence, score = estimate_up(planes)
    frame = regularize_room(planes, up, debug)

    world = np.eye(4)
    world[:3, :3] = frame.T

    gravity = {
        "up": frame[:, 1].tolist(),
        "confidence": gravity_confidence,
    }

    if debug is not None:
        debug.gravity_evidence(source, score)

    cloud = xyz[valid]

    if not len(cloud):
        raise ValueError("No valid points for scene bounds")

    bounds = np.percentile(cloud, [1, 99], axis=0).tolist()

    trim_planes(planes, rays @ frame, depth, cloud @ frame, debug)

    return planes, gravity, world, xyz, bounds


def tangent_axes(axis):
    return tuple(i for i in range(3) if i != axis)


def directed(points, axis):
    """Coordinates along +first, -first, +second, -second tangent axes."""
    u, v = tangent_axes(axis)
    return points[..., [u, u, v, v]] * [1, -1, 1, -1]


def ray_hits(plane, rays):
    axis = plane["axis"]
    coord = position(plane)
    den = rays[..., axis]
    t = np.divide(coord, den, out=np.zeros(den.shape), where=abs(den) > 1e-12)
    return t, directed(rays * t[..., None], axis)


def negative_limits(values, positive_bounds, negative):
    limits = np.full(4, np.inf)

    for side in range(4):
        transverse = 2 if side < 2 else 0

        outside = values[..., side] > positive_bounds[side]

        within_span = (values[..., transverse] <= positive_bounds[transverse]) & (
            values[..., transverse + 1] <= positive_bounds[transverse + 1]
        )

        candidates = negative & outside & within_span

        if candidates.sum() >= 40:
            limits[side] = np.percentile(values[..., side][candidates], 5)

    return limits


def interval(plane, axis):
    i = 2 * tangent_axes(plane["axis"]).index(axis)
    return -plane["limits"][i + 1], plane["limits"][i]


def position(plane):
    return -plane["sign"] * plane["distance"]


def junction(a, b):
    """Perpendicular rectangles meeting along a nonzero line (X, T or L)."""
    axis_a, axis_b = a["axis"], b["axis"]
    if axis_a == axis_b:
        return None
    shared_axis = 3 - axis_a - axis_b
    a_min, a_max = interval(a, axis_b)
    b_min, b_max = interval(b, axis_a)
    a_low, a_high = interval(a, shared_axis)
    b_low, b_high = interval(b, shared_axis)
    x, y = position(b), position(a)
    eps = 1e-6 * max(1.0, abs(x), abs(y), a_max-a_min, b_max-b_min)
    if not (
        a_min-eps <= x <= a_max+eps
        and b_min-eps <= y <= b_max+eps
        and min(a_high, b_high)-max(a_low, b_low) > eps
    ):
        return None
    a_inside = a_min+eps < x < a_max-eps
    b_inside = b_min+eps < y < b_max-eps
    return a_inside, b_inside, eps


def cut_pairs(planes, rays, debug=None):
    """Cut X and T junctions, preferentially removing unsupported mask area.

    The original masks remain immutable. A proposed cut must preserve a
    nonempty portion of the plane's observed mask and a nondegenerate rectangle.
    At most one cut per pair; L corners already terminate on both planes.
    """
    projected = []
    for p in planes:
        t, values = ray_hits(p, rays)
        inside = (t > 0) & (values <= p["limits"] + 1e-9).all(axis=-1)
        xy = values[inside][:, [0, 2]]
        support = p["mask"][inside]
        projected.append((xy, support, max(int(support.sum()), 1)))

    for i, j in combinations(range(len(planes)), 2):
        a, b = planes[i], planes[j]
        hit = junction(a, b)
        if hit is None:
            continue
        ai, bi, eps = hit
        if not (ai or bi):
            continue  # L junction
        choices = []
        for idx, p, q, interior in ((i, a, b, ai), (j, b, a, bi)):
            if not interior:
                continue  # This plane already ends at the other plane.
            edge = 2 * tangent_axes(p["axis"]).index(q["axis"])
            t = position(q)
            xy, support, original_count = projected[idx]
            current_count = int(support.sum())
            for side, limit in ((edge, t), (edge + 1, -t)):
                old = p["limits"]
                if old[side]-limit <= eps or limit + old[side ^ 1] <= eps:
                    continue
                coord = xy[:, side // 2] * (1 if side % 2 == 0 else -1)
                remove = coord > limit + 1e-9
                lost = int(np.count_nonzero(remove & support))
                if current_count <= lost:
                    continue
                # Normalize mask loss across differently sized masks. Among
                # equally safe cuts, prefer the region least covered by its
                # own mask; then the smaller cut to preserve occluded geometry.
                removed_pixels = int(remove.sum())
                occupied_fraction = lost / max(removed_pixels, 1)
                transverse = 2 if side < 2 else 0
                area = (old[side] - limit) * sum(old[transverse : transverse + 2])
                score = (lost / original_count, occupied_fraction, area, idx, side)
                choices.append((score, idx, side, limit, remove, lost, removed_pixels))
        if not choices:
            if debug is not None:
                debug.plane_audit.append({"status": "unresolved_plane_junction", "planes": [i, j]})
            continue
        _, idx, side, limit, remove, lost, removed_pixels = min(choices, key=lambda c: c[0])
        old = float(planes[idx]["limits"][side])
        planes[idx]["limits"][side] = limit
        xy, support, original_count = projected[idx]
        projected[idx] = (xy[~remove], support[~remove], original_count)
        if debug is not None:
            debug.plane_audit.append({
                "status": "plane_junction_trimmed",
                "junction": "X" if ai and bi else "T",
                "planes": [i, j], "trimmed_plane": idx, "side": side,
                "old_limit": old, "new_limit": float(limit),
                "lost_mask_pixels": lost, "removed_projected_pixels": removed_pixels,
                "lost_mask_fraction": lost / original_count,
            })


def set_back_limits(planes):
    """Bound the negative side by 1/4 of the nearest overlapping parallel plane.

    None represents an unbounded rear region (JSON-safe). The distance is
    measured along the negative normal in the shared Manhattan frame.
    """
    for i, p in enumerate(planes):
        nearest = np.inf
        for j, q in enumerate(planes):
            if i == j or p["axis"] != q["axis"]:
                continue
            gap = (position(p) - position(q)) * p["sign"]
            eps = 1e-6 * max(1.0, abs(position(p)), abs(position(q)))
            if gap <= eps:
                continue
            overlaps = []
            for axis in tangent_axes(p["axis"]):
                a, b = interval(p, axis), interval(q, axis)
                overlaps.append(min(a[1], b[1]) - max(a[0], b[0]))
            if min(overlaps) > eps:
                nearest = min(nearest, gap)
        p["back_limit"] = float(0.25 * nearest) if np.isfinite(nearest) else None


def trim_planes(planes, rays, depth, cloud, debug=None):
    """Trim Manhattan rectangles using mask support and plane junctions."""
    lo, hi = np.percentile(cloud, [1, 99], axis=0)

    kept = []
    for p in planes:
        axis = p["axis"]
        coord = position(p)
        t, values = ray_hits(p, rays)

        hits = p["mask"] & (t > 0)
        if not hits.any():
            if debug is not None:
                debug.plane_audit.append(
                    {"kind": p["kind"], "status": "no_forward_ray_hits"}
                )
            continue
        positive = values[hits].max(axis=0)
        del p["cloud"]
        kept.append(p)

        negative = (t > 0) & (depth > 0) & ~p["mask"] & (depth - t > 0.05 * depth)

        p["limits"] = negative_limits(values, positive, negative)

        for j, k in enumerate(tangent_axes(axis)):
            lo[k] = min(lo[k], -positive[2 * j + 1])
            hi[k] = max(hi[k], positive[2 * j])

        lo[axis] = min(lo[axis], coord)
        hi[axis] = max(hi[axis], coord)


    planes[:] = kept
    pad = max(float(np.linalg.norm(hi - lo)) * 0.1, 1e-4)

    for p in planes:
        u, v = tangent_axes(p["axis"])
        cap = np.array(
            [
                hi[u] + pad,
                -lo[u] + pad,
                hi[v] + pad,
                -lo[v] + pad,
            ]
        )
        p["limits"] = np.where(np.isinf(p["limits"]), cap, p["limits"])

    cut_pairs(planes, rays, debug)
    set_back_limits(planes)


def polygon(plane, frame):
    """Four camera-coordinate vertices, wound toward the camera-facing normal."""
    a, b, c, d = plane["limits"]
    axis = plane["axis"]
    u, v = tangent_axes(axis)
    vertices = np.zeros((4, 3))
    vertices[:, axis] = position(plane)
    vertices[:, u] = [-b, a, a, -b]
    vertices[:, v] = [-d, -d, c, c]
    vertices = vertices @ frame.T
    normal = frame[:, axis] * plane["sign"]
    if np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]) @ normal < 0:
        vertices = vertices[::-1]
    return vertices
