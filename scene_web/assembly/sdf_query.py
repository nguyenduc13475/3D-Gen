"""Differentiable queries and interior sampling in normalized object space."""

import numpy as np
import torch

from scene_web.geometry.geometry_math import as_float_tensor


class SDF:
    def __init__(self, cache, device):
        self.grid = as_float_tensor(cache["sdf"], device)
        self.origin = as_float_tensor(cache["origin"], device)
        self.axes = as_float_tensor(cache["sdf_axes"], device)
        self.pitch = float(cache["pitch"])
        self.shape = torch.tensor(self.grid.shape, device=device, dtype=torch.long)
        self.upper = (self.shape - 1).to(self.grid.dtype)
        self.last_cell = self.shape - 2

    def __call__(self, points):
        """Trilinear SDF with differentiable distance extension outside the grid."""
        q = (points @ self.axes - self.origin) / self.pitch
        bounded = torch.minimum(q.clamp_min(0), self.upper)
        lo = torch.minimum(bounded.floor().long(), self.last_cell)
        x, y, z = lo.unbind(-1)
        u, v, w = (bounded - lo).unbind(-1)

        c000 = self.grid[x, y, z]
        c001 = self.grid[x, y, z + 1]
        c010 = self.grid[x, y + 1, z]
        c011 = self.grid[x, y + 1, z + 1]
        c100 = self.grid[x + 1, y, z]
        c101 = self.grid[x + 1, y, z + 1]
        c110 = self.grid[x + 1, y + 1, z]
        c111 = self.grid[x + 1, y + 1, z + 1]
        c00 = torch.lerp(c000, c001, w)
        c01 = torch.lerp(c010, c011, w)
        c10 = torch.lerp(c100, c101, w)
        c11 = torch.lerp(c110, c111, w)
        c0 = torch.lerp(c00, c01, v)
        c1 = torch.lerp(c10, c11, v)
        value = torch.lerp(c0, c1, u)
        offset = q - bounded
        outside = torch.linalg.vector_norm(offset, dim=-1) * self.pitch
        return torch.where(outside > 0, value.clamp_min(0) + outside, value)


def sdf_domain_corners(cache):
    """Eight local-space corners of the entire stored SDF domain."""
    lo = np.asarray(cache["origin"])
    hi = lo + (np.asarray(cache["sdf"].shape) - 1) * float(cache["pitch"])
    corners = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    return corners @ np.asarray(cache["sdf_axes"]).T


def sample_interior(cache, count, seed):
    """Sample negative SDF grid nodes and estimate interior volume."""
    ids = np.argwhere(np.asarray(cache["sdf"]) < 0)
    if not len(ids):
        return np.empty((0, 3)), 0.0

    rng = np.random.default_rng(seed)
    take = rng.choice(len(ids), min(count, len(ids)), replace=False)

    pitch = float(cache["pitch"])
    p = (cache["origin"] + ids[take] * pitch) @ np.asarray(cache["sdf_axes"]).T

    return p, float(len(ids) * pitch**3)
