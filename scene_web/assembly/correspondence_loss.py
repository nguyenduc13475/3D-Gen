"""Weighted pixel reprojection and axial depth residual in the GL camera frame."""

import numpy as np
import torch

from scene_web.common.constants import CORRESPONDENCE_DEPTH_WEIGHT
from scene_web.geometry.geometry_math import as_float_tensor, transform_points_tensor


class CorrespondenceLoss:
    def __init__(self, path, k, device, radius):
        with np.load(path, allow_pickle=False) as data:
            x, uv, w, target = (
                np.asarray(data[key]) for key in ("xyz", "target_uv", "weights", "target_xyz")
            )
            pixel_scale = float(data["pixel_scale"])
        if not (
            x.ndim == 2
            and x.shape[1] == 3
            and uv.shape == (len(x), 2)
            and w.shape == (len(x),)
            and target.shape == x.shape
            and (target[:, 2] < -1e-6).all()
            and np.isfinite(radius) and radius > 0
            and len(x) >= 12
            and all(np.isfinite(v).all() for v in (x, uv, w, k, target))
            and (w > 0).all()
            and np.isfinite(pixel_scale)
            and pixel_scale > 0
        ):
            raise ValueError("Invalid MASt3R inlier correspondences")
        self.x = as_float_tensor(x, device)
        self.uv = as_float_tensor(uv, device)
        self.k = as_float_tensor(k, device)
        self.pixel_scale = pixel_scale
        self.depth_scale = float(radius)
        self.target_depth = as_float_tensor(-target[:, 2], device)
        w = w.astype(np.float64)
        self.w = as_float_tensor(w / w.sum(), device)

    def __call__(self, matrices):
        xyz = transform_points_tensor(self.x, matrices)
        # GL -> CV: +X right, +Y down, +Z forward.
        cv = xyz * xyz.new_tensor([1, -1, -1])
        homogeneous = cv @ self.k.T
        depth = cv[..., 2]
        uv = homogeneous[..., :2] / depth.clamp_min(1e-6)[..., None]
        delta = (uv - self.uv) / self.pixel_scale
        depth_delta = (depth - self.target_depth) / self.depth_scale
        loss = ((delta.square().sum(-1) + CORRESPONDENCE_DEPTH_WEIGHT * depth_delta.square()) * self.w).sum(-1)
        # Invalid projection must not be accepted as a good fit. Existing
        # optimizer nonfinite fallback retains the second-pass pose.
        return torch.where((depth > 1e-6).all(-1), loss, torch.inf)
