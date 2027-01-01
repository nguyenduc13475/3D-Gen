"""Undirected contact evidence from neighbouring masks and observed 3D points."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from scene_web.common.constants import (
    DEFAULT_CONTACT_EVIDENCE_THRESHOLD,
    DEFAULT_CONTACT_PIXEL_RATIO,
    DEFAULT_CONTACT_DEPTH_RATIO,
)


def collect_evidence(
    rows,
    masks,
    points,
    valid,
    k,
    threshold=DEFAULT_CONTACT_EVIDENCE_THRESHOLD,
    *,
    debug=None,
    pixel_ratio=DEFAULT_CONTACT_PIXEL_RATIO,
    depth_ratio=DEFAULT_CONTACT_DEPTH_RATIO,
):
    depth = points[..., 2]
    if debug is not None:
        yy, xx = np.indices(depth.shape)
        uv = np.stack([xx, yy], axis=-1)
    radius = max(4.0, pixel_ratio * min(depth.shape))
    expanded = [distance_transform_edt(~m) <= radius for m in masks]
    pairs = []
    relative_tolerance = max(depth_ratio, 4 / min(k[0, 0], k[1, 1]))
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            if rows[a].get("kind") == rows[b].get("kind") == "plane":
                continue
            ma = masks[a] & expanded[b] & valid
            mb = masks[b] & expanded[a] & valid
            if not ma.any() or not mb.any():
                continue
            pa, pb = points[ma], points[mb]
            # Relative depth tolerance, with a four-pixel spatial floor.
            z = float(np.median(np.r_[depth[ma], depth[mb]]))
            tolerance = z * relative_tolerance
            da, ia = cKDTree(pb).query(pa)
            db, _ = cKDTree(pa).query(pb)
            ca, cb = da <= tolerance, db <= tolerance
            score = float((ca.mean() + cb.mean()) / 2)
            accepted = min(ca.sum(), cb.sum()) >= 3 and score >= threshold
            if accepted:
                pairs.append({"a": rows[a]["id"], "b": rows[b]["id"], "score": score})
            if debug is not None:
                debug.contact_attempt(
                    rows[a]["id"],
                    rows[b]["id"],
                    score,
                    accepted,
                    tolerance,
                    da,
                    db,
                    ca,
                    cb,
                    uv[ma][ca],
                    uv[mb][ia[ca]],
                )
    return pairs
