"""Fit a shared Manhattan frame and convert fitted planes to its coordinates."""

import numpy as np


def estimate_up(planes):
    """Select vertical evidence by mask area and wall-pair conditioning; plane normals are unit vectors."""
    camera_up = np.array([0.0, 1.0, 0.0])
    areas = [int(np.asarray(p["mask"]).sum()) for p in planes]
    normals = [p["normal"] for p in planes]
    walls = [i for i, p in enumerate(planes) if p["kind"] == "wall"]
    candidates = []
    for i, p in enumerate(planes):
        if p["kind"] in ("floor", "ground", "ceiling"):
            source = "ceiling_normal" if p["kind"] == "ceiling" else "floor_normal"
            candidates.append((areas[i], normals[i], source, 0.75))
    for pos, i in enumerate(walls):
        for j in walls[pos + 1 :]:
            cross = np.cross(normals[i], normals[j])
            length = np.linalg.norm(cross)
            if length > 0.15:
                score = min(areas[i], areas[j]) * length**2
                candidates.append((score, cross / length, "wall_intersection", 0.5))
    if candidates:
        score, up, source, confidence = max(candidates, key=lambda c: c[0])
    else:
        score, up, source, confidence = 0.0, camera_up, "camera_up", 0.0
        if walls:
            i = max(walls, key=lambda i: areas[i])
            n = normals[i]
            projected = camera_up - n * (n @ camera_up)
            length = np.linalg.norm(projected)
            if length >= 1e-8:
                up = projected / length
                source, confidence = "single_wall", 0.25
    if up @ camera_up < 0:
        up = -up
    return up, source, confidence, float(score)


def regularize_room(planes, up, debug=None):
    """Fit a hard Manhattan frame initialized from the selected up vector.
    Convert planes in place to axis, sign, distance and limits.
    Use the mean observed point to locate each regularized plane.
    Return the shared frame (columns are Manhattan axes in camera coordinates).
    """
    old = np.array([p["normal"] for p in planes])
    walls = sorted(
        [i for i, p in enumerate(planes) if p["kind"] == "wall"],
        key=lambda i: -int(np.asarray(planes[i]["mask"]).sum()),
    )
    for i in walls:
        projected = old[i] - up * (old[i] @ up)
        length = np.linalg.norm(projected)
        if length >= 1e-8:
            x = projected / length
            break
    else:
        axis = np.eye(3)[np.argmin(abs(up))]
        x = axis - up * (axis @ up)
        x /= np.linalg.norm(x)
    z = np.cross(x, up)
    x = np.cross(up, z)
    frame = np.stack([x, up, z], 1)
    if not planes:
        return frame
    axes = []
    targets = []
    weights = []
    for i, p in enumerate(planes):
        axis = (
            1
            if p["kind"] != "wall"
            else (0 if abs(old[i] @ x) >= abs(old[i] @ z) else 2)
        )
        target = np.eye(3)[axis] * (1 if old[i] @ frame[:, axis] >= 0 else -1)
        axes.append(axis)
        targets.append(target)
        weights.append(np.sqrt(max(int(np.asarray(p["mask"]).sum()), 1)))
    targets = np.asarray(targets)
    weights = np.asarray(weights)
    u, _, vt = np.linalg.svd((old * weights[:, None]).T @ targets)
    frame = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    if frame[:, 1] @ up < 0:
        frame[:, 1:] *= -1
    for i, (p, axis) in enumerate(zip(planes, axes)):
        cloud = p["cloud"] @ frame
        coord = float(cloud[:, axis].mean())
        sign = -1 if coord > 0 else 1
        if debug is not None:
            debug.room_plane(
                p["kind"], old[i], sign * frame[:, axis], cloud[:, axis] - coord
            )
        del p["normal"]
        p.update(
            axis=axis,
            sign=sign,
            distance=abs(coord),
            limits=np.full(4, np.inf),
            cloud=cloud,
        )
    return frame
