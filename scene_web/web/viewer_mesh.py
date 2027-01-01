"""Convert source mesh appearance to vertex colors for proxy export."""

import numpy as np


def vertex_colors(mesh):
    visual = mesh.visual
    if visual.kind == "texture":
        visual = visual.to_color()
    if visual.kind in ("vertex", "face"):
        return np.asarray(visual.vertex_colors, dtype=np.uint8)[:, :3]
    return np.tile([190, 190, 190], (len(mesh.vertices), 1)).astype(np.uint8)
