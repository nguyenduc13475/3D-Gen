"""Single-parent local reference from pass-one mesh Manhattan bounding boxes."""

import numpy as np

from scene_web.geometry.geometry_math import (
    camera_rays,
    make_similarity_pose,
    transform_points,
)


def pass_one_vertices(ev, i, pose):
    """Normalized mesh vertices in Manhattan coordinates at the retained pass-one pose."""
    parts = ev.meshes[i]
    if not parts:
        return np.empty((0, 3), dtype=float)
    vertices = np.concatenate([np.asarray(m.vertices) for m in parts])
    matrix = ev.camera_to_world @ np.asarray(pose["matrix"], dtype=float)
    p = transform_points(vertices, matrix)
    return p[np.isfinite(p).all(1)]


def support_test(a, b, base, excess=0.15):
    """Test the child's bottom band, not its overhanging upper geometry."""
    if a is None or b is None or not len(base):
        return {"eligible": False, "reason": "missing_mesh_vertices"}
    height = float(a[1, 1] - a[0, 1])
    if height <= 1e-8:
        return {"eligible": False, "reason": "degenerate_parent_height"}
    ratio = float((b[0, 1] - a[0, 1]) / height)
    lo, hi = a[0, [0, 2]], a[1, [0, 2]]
    parent_area = float(np.prod(hi - lo))
    child_area = float(np.prod(b[1, [0, 2]] - b[0, [0, 2]]))
    size_ok = parent_area > child_area
    margin = excess * (hi - lo)
    horizontal = base[:, [0, 2]]
    inside = np.all((horizontal >= lo - margin) & (horizontal <= hi + margin), axis=1)
    fraction = float(inside.mean())
    centre = np.median(horizontal, axis=0)
    centre_ok = bool(np.all((centre >= lo - margin) & (centre <= hi + margin)))
    vertical_ok = 0.5 <= ratio <= 1.5
    footprint_ok = centre_ok or fraction >= 0.25
    failures = [
        name
        for ok, name in (
            (vertical_ok, "bottom_height_outside_band"),
            (footprint_ok, "base_outside_parent_footprint"),
            (size_ok, "parent_footprint_not_larger"),
        )
        if not ok
    ]
    return {
        "eligible": not failures,
        "reason": "eligible" if not failures else "; ".join(failures),
        "height_ratio": ratio,
        "height_ok": vertical_ok,
        "base_fraction": fraction,
        "base_center_inside": centre_ok,
        "footprint_ok": footprint_ok,
        "parent_footprint_area": parent_area,
        "child_footprint_area": child_area,
        "footprint_size_ok": size_ok,
        "top_gap": float(abs(b[0, 1] - a[1, 1])),
        "base_points": len(base),
        "base_bounds": np.stack((base.min(0), base.max(0))).tolist(),
    }


def reference_parents(ev, order, records):
    index = {a["id"]: i for i, a in enumerate(ev.assets)}
    clouds = {
        aid: pass_one_vertices(ev, index[aid], records[aid]["pose"]) for aid in order
    }
    boxes = {
        aid: np.stack((p.min(0), p.max(0))) if len(p) else None
        for aid, p in clouds.items()
    }
    bases = {}
    for aid, p in clouds.items():
        box = boxes[aid]
        bases[aid] = (
            p[p[:, 1] <= box[0, 1] + 0.15 * (box[1, 1] - box[0, 1]) + 1e-8]
            if box is not None
            else p
        )
    parents, diagnostics = {}, {}
    rank = {aid: i for i, aid in enumerate(order)}
    for child in order:
        rows = []
        for aid in order:
            if aid == child:
                continue
            row = support_test(boxes[aid], boxes[child], bases[child])
            row.update(
                parent=aid,
                child=child,
                earlier=rank[aid] < rank[child],
                bottom_height=float(boxes[aid][0, 1])
                if boxes[aid] is not None
                else None,
            )
            if not row["earlier"]:
                row["eligible"] = False
                row["reason"] = "not_inserted_yet; " + row["reason"]
            rows.append(row)
        eligible = sorted(
            (row for row in rows if row["eligible"]),
            key=lambda row: (-row["bottom_height"], -rank[row["parent"]]),
        )
        parents[child] = eligible[0]["parent"] if eligible else None
        for n, row in enumerate(eligible):
            row["rank"] = n + 1
            row["reason"] = "selected" if n == 0 else "eligible_lower_rank"
        diagnostics[child] = rows
    return (
        parents,
        {aid: None if box is None else box.tolist() for aid, box in boxes.items()},
        diagnostics,
    )


def support_frame(ev, state, i):
    aid = ev.assets[i]["id"]
    parent = state["reference_parents"][aid]
    frame = {
        "status": "identity",
        "reason": "no_support_parent",
        "matrix": np.eye(4).tolist(),
        "neighbours": [],
    }
    frame["candidate_parent"] = parent
    if parent is None:
        return frame
    j = state["asset_index"][parent]
    if not state["active"][j]:
        alternatives = sorted(
            (
                row
                for row in state.get("reference_diagnostics", {}).get(aid, [])
                if row["eligible"]
                and state["active"][state["asset_index"][row["parent"]]]
            ),
            key=lambda row: row["rank"],
        )
        if not alternatives:
            frame["reason"] = "support_parent_rejected"
            return frame
        parent = alternatives[0]["parent"]
        j = state["asset_index"][parent]
    base = state["reference_base"][parent]
    matrix = np.asarray(state["poses"][j]["matrix"]) @ np.linalg.inv(
        np.asarray(base["matrix"])
    )
    frame.update(
        status="mapped",
        reason="support_parent",
        matrix=matrix.tolist(),
        neighbours=[parent],
    )
    return frame


def project(points, k):
    cv = points * np.array([1.0, -1.0, -1.0])
    return (cv @ k.T)[:, :2] / cv[:, 2:3]


def compose_pose(frame, pose):
    m = np.asarray(frame["matrix"]) @ np.asarray(pose["matrix"])
    s = np.linalg.norm(m[:3, 0])
    return make_similarity_pose(m[:3, 3], m[:3, :3] / s, s)


def mapped_mask(ev, i, frame):
    """Project observed depth samples; only the resulting bounding box is used."""
    mask = np.asarray(ev.masks[i], bool)
    if frame["status"] == "identity":
        return mask
    y, x = np.where(mask & ev.depth_valid & np.isfinite(ev.depth) & (ev.depth > 0))
    p = camera_rays(np.stack((x, y), axis=-1), ev.k) * ev.depth[y, x, None]
    p = transform_points(p * [1, -1, -1], np.asarray(frame["matrix"]))
    p = p[np.isfinite(p).all(1) & (p[:, 2] < -1e-6)]
    uv = project(p, ev.k)
    h, w = mask.shape
    valid = (
        np.isfinite(uv).all(1)
        & (uv[:, 0] >= -0.5)
        & (uv[:, 0] < w - 0.5)
        & (uv[:, 1] >= -0.5)
        & (uv[:, 1] < h - 0.5)
    )
    xy = np.rint(uv[valid]).astype(int)
    out = np.zeros_like(mask)
    out[xy[:, 1], xy[:, 0]] = True
    return out


def mapped_correspondence(ev, i, frame, mask):
    """Write a derived optimizer input; never overwrite original pass-two data."""
    aid = ev.assets[i]["id"]
    with np.load(ev.folder / f"{aid}-correspondence.npz") as data:
        pair = {k: data[k] for k in data.files}
    if frame["status"] != "identity":
        p = transform_points(pair["target_xyz"], np.asarray(frame["matrix"]))
        if not np.isfinite(p).all() or not (p[:, 2] < -1e-6).all():
            return False
        pair["target_xyz"] = p.astype(np.float32)
        pair["target_uv"] = project(p, ev.k).astype(np.float32)
        y, x = np.where(mask)
        if not len(x):
            return False
        pair["pixel_scale"] = np.float32(
            np.hypot(x.max() - x.min() + 1, y.max() - y.min() + 1)
        )
    np.savez_compressed(ev.folder / f"{aid}-reference-correspondence.npz", **pair)
    return True
