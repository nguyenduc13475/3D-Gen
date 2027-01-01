"""Geometry of finite structural rectangles."""

import numpy as np


def rectangle_frame(corners):
    """Return a corner, two unit edge directions, and their lengths."""
    corners = np.asarray(corners, dtype=float)
    origin = corners[0]
    edges = corners[[1, 3]] - origin
    lengths = np.linalg.norm(edges, axis=1)
    basis = (edges / lengths[:, None]).T
    return origin, basis, lengths
