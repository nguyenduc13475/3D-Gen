"""Largest-first ownership and local-density residual prompts."""

import math

import numpy as np
import torch
from torch.nn.functional import conv2d

from scene_web.common.constants import (
    DEFAULT_MASK_MAX_TRIM,
    DEFAULT_RESIDUAL_DENSITY_THRESHOLD,
    DEFAULT_RESIDUAL_SIGMA,
    MIN_MASK_PIXELS,
    RAM_CROP_FRACTION,
    RAM_CROP_GAIN_THRESHOLD,
    RAM_PATCH_DIVISOR,
)


def claim(
    raw, occupied, area, max_trim=DEFAULT_MASK_MAX_TRIM, min_area=MIN_MASK_PIXELS
):
    kept = raw & ~occupied
    kept_area = int(torch.count_nonzero(kept).item())
    ratio = kept_area / max(area, 1)
    ok = area > 0 and kept_area >= min_area and ratio >= 1 - max_trim
    return kept, ok, ratio


def largest_first(candidates, shape, max_trim=DEFAULT_MASK_MAX_TRIM, device="cuda"):
    occupied = torch.zeros(shape, dtype=torch.bool, device=device)
    chosen = []

    for c in sorted(
        candidates,
        key=lambda c: (-c["area"], -c["score"], c["candidate_id"]),
    ):
        mask, ok, _ = claim(c["mask"], occupied, c["area"], max_trim)

        if ok:
            chosen.append(
                {
                    "mask": mask,
                    "score": c["score"],
                    "source": c["source"],
                    "candidate_id": c["candidate_id"],
                }
            )
            occupied |= mask

    return chosen, occupied


def residual_peak(
    available,
    priority,
    sigma=DEFAULT_RESIDUAL_SIGMA,
    threshold=DEFAULT_RESIDUAL_DENSITY_THRESHOLD,
):
    """Select the highest density times priority; return the unmodified density.

    Priority is independent of coverage and lies in [0, 1]. Zero forbids a prompt.
    """
    radius = int(4.0 * sigma + 0.5)
    with (
        torch.autocast(available.device.type, enabled=False),
        torch.backends.cudnn.flags(allow_tf32=False),
    ):
        x = torch.arange(
            -radius, radius + 1, device=available.device, dtype=torch.float32
        )
        kernel = torch.exp(-0.5 * (x / sigma).square())
        kernel /= kernel.sum()
        density = conv2d(
            available.float()[None, None],
            kernel.view(1, 1, 1, -1),
            padding=(0, radius),
        )
        density = conv2d(density, kernel.view(1, 1, -1, 1), padding=(radius, 0))[0, 0]
    score = (density * priority).masked_fill(~available | (priority == 0), -torch.inf)
    value, flat = score.flatten().max(dim=0)
    value = float(value.item())
    if not math.isfinite(value) or value <= threshold:
        return None, density
    y, x = divmod(int(flat.item()), available.shape[1])
    return ([x, y], value), density


def suppress_priority(priority, point, tau):
    """Multiply priority by one minus a unit-peak Gaussian centred at point."""
    h, w = priority.shape
    x = torch.arange(w, device=priority.device, dtype=torch.float32) - point[0]
    y = torch.arange(h, device=priority.device, dtype=torch.float32) - point[1]
    distance_sq = x.square()[None, :] + y.square()[:, None]
    priority.mul_(-torch.expm1(-distance_sq / (2 * tau**2)))


def greedy_crop(available, priority, density, point, trace=None):
    """Grow a peak-containing rectangle by the best mean-score border strip."""
    h, w = available.shape
    max_w = max(1, int(w * RAM_CROP_FRACTION))
    max_h = max(1, int(h * RAM_CROP_FRACTION))
    p = max(1, min(min(h, w) // RAM_PATCH_DIVISOR, max_w, max_h))
    x, y = point
    x0 = min(max(0, x - p // 2), w - p)
    y0 = min(max(0, y - p // 2), h - p)
    x1, y1 = x0 + p, y0 + p

    if trace is not None:
        trace.append({"box": [x0, y0, x1, y1], "border_mean": None})

    score = (density * priority).masked_fill(~available, 0).float().cpu().numpy()
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = score.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)

    def mean(box):
        l, t, r, b = box
        total = integral[b, r] - integral[t, r] - integral[b, l] + integral[t, l]
        return total / ((r - l) * (b - t))

    while True:
        dx = min(p, max_w - (x1 - x0))
        dy = min(p, max_h - (y1 - y0))
        left, right = max(0, x0 - dx), min(w, x1 + dx)
        top, bottom = max(0, y0 - dy), min(h, y1 + dy)
        strips = []
        if left < x0:
            strips.append(((left, y0, x0, y1), (left, y0, x1, y1)))
        if right > x1:
            strips.append(((x1, y0, right, y1), (x0, y0, right, y1)))
        if top < y0:
            strips.append(((x0, top, x1, y0), (x0, top, x1, y1)))
        if bottom > y1:
            strips.append(((x0, y1, x1, bottom), (x0, y0, x1, bottom)))
        if not strips:
            break
        strip, box = max(strips, key=lambda candidate: mean(candidate[0]))
        if mean(strip) <= RAM_CROP_GAIN_THRESHOLD:
            break
        x0, y0, x1, y1 = box
        if trace is not None:
            trace.append({"box": list(box), "border_mean": float(mean(strip))})
    return x0, y0, x1, y1
