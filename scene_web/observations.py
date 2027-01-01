"""Load native MoGe observations and prepare the render-resolution reference."""

from pathlib import Path

import numpy as np
from PIL import Image

from scene_web.geometry.geometry_math import resize_intrinsics


def prepare_observations(spec):
    folder = Path(spec["directory"])
    image = Image.open(folder / "media.png").convert("RGB")
    with np.load(folder / "geometry.npz", allow_pickle=False) as data:
        points = data["points"].astype(np.float32, copy=False)
        valid = data["mask"].astype(bool, copy=False)
        k = data["intrinsics"]
    if (
        points.shape != (image.height, image.width, 3)
        or valid.shape != points.shape[:2]
    ):
        raise ValueError("MoGe geometry must match the input image")
    valid &= np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    if not valid.any():
        raise ValueError("MoGe returned no valid points")
    points[~valid] = 0
    return image, points, valid, k


def prepare_render_observations(spec):
    """Only rendering uses a separate resolution; preserve metric axial depth."""
    folder = Path(spec["directory"])
    image, points, valid, k = prepare_observations(spec)
    ratio = spec["options"]["resolution"] / max(image.size)
    size = tuple(max(16, round(v * ratio)) for v in image.size)
    k = resize_intrinsics(k, image.size, size)
    depth = np.asarray(
        Image.fromarray(points[..., 2]).resize(size, Image.Resampling.NEAREST)
    ).copy()
    valid = np.asarray(Image.fromarray(valid).resize(size, Image.Resampling.NEAREST))
    depth[~valid] = 0
    if not valid.any():
        raise ValueError("No valid MoGe samples at render resolution")
    reference = image.resize(size, Image.Resampling.LANCZOS)
    np.savez_compressed(
        folder / "observations.npz",
        depth=depth,
        valid=valid,
        K=k,
        image=np.asarray(reference),
    )
    reference.save(folder / "reference.png")
    return image.size, size, depth, valid, k
