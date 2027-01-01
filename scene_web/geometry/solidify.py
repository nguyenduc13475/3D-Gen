"""Repair voxel collision occupancy without modifying render meshes."""

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
)


def solidify_sdf(sdf, pitch, *, open_mesh=False, radius=2):
    """Close small openings, fill enclosed voids, rebuild signed Euclidean distances.

    Distances use a half-cell interface correction. For open meshes, the
    unsigned near-surface band provides a shell even when sign queries fail.
    Keep original field if occupancy is unchanged or no material can be found.
    """
    sdf = np.asarray(sdf, dtype=np.float32)
    original = sdf < 0
    seed = original | (np.abs(sdf) <= 0.9 * pitch) if open_mesh else original
    pad = radius + 1
    occ = np.pad(seed, pad)
    x, y, z = np.ogrid[-radius : radius + 1, -radius : radius + 1, -radius : radius + 1]
    ball = x * x + y * y + z * z <= radius * radius
    dilated = binary_dilation(occ, structure=ball)
    closed = binary_erosion(dilated, structure=ball) | occ
    # Flood-fill before erosion as well: a thin shell can reopen during
    # ordinary closing even when dilation temporarily seals its opening.
    sealed = binary_fill_holes(dilated)
    filled = binary_fill_holes(binary_erosion(sealed, structure=ball) | closed)
    sl = (slice(pad, -pad),) * 3
    repaired = filled[sl]
    stats = {
        "original_negative": int(original.sum()),
        "shell_added": int((seed & ~original).sum()),
        "closing_added": int((closed & ~occ).sum()),
        "hole_filled": int((filled & ~closed).sum()),
        "final_negative": int(repaired.sum()),
        "closing_radius": radius,
        "rebuilt": bool(np.any(repaired != original) and repaired.any()),
    }
    if not stats["rebuilt"]:
        return sdf, stats
    outside = distance_transform_edt(~filled)
    inside = distance_transform_edt(filled)
    result = (outside - inside + np.where(filled, 0.5, -0.5)) * pitch
    return np.ascontiguousarray(result[sl], dtype=np.float32), stats
