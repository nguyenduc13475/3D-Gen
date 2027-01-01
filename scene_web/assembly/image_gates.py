"""Image bounding boxes and final projected-size gate."""

import numpy as np

from scene_web.common.constants import DEFAULT_JOINT_BBOX_RATIO


def box(mask):
    x = np.flatnonzero(mask.any(axis=0))
    y = np.flatnonzero(mask.any(axis=1))
    if not x.size:
        return None
    return int(x[0]), int(y[0]), int(x[-1] + 1), int(y[-1] + 1)


def bbox_gate(target, predicted, max_ratio=DEFAULT_JOINT_BBOX_RATIO):
    a, b = box(target), box(predicted)
    if a is None or b is None:
        return {"ok": True, "reason": "bbox_unobservable", "verified": False}
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    slack = max(2.0, max(target.shape) * 0.01)
    ratios = [
        max((bw + slack) / (aw + slack), (aw + slack) / (bw + slack)),
        max((bh + slack) / (ah + slack), (ah + slack) / (bh + slack)),
    ]
    ok = max(ratios) <= max_ratio
    return {
        "ok": ok,
        "verified": True,
        "reason": "bbox_size_match" if ok else "gross_bbox_size_mismatch",
        "ratios": ratios,
        "threshold": max_ratio,
        "target": list(a),
        "rendered": list(b),
    }


def occlusion_depth(ev, state, i, fixed):
    """Combine committed render depth with observations of unplaced objects."""
    excluded = np.asarray(ev.masks[i], dtype=bool).copy()
    for j, active in enumerate(state["active"]):
        if active and j != i:
            excluded |= np.asarray(ev.masks[j], dtype=bool)
    observed = np.where(ev.depth_valid & ~excluded, ev.depth, np.inf)
    return np.minimum(fixed, observed)
