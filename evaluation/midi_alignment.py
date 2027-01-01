"""Inference-only global similarity calibration of normalized MIDI geometry."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from external_worker import save, shared_inputs
from metrics import load_mesh, sample
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def fit(pairs):
    # Equal per-instance samples; partial observation to full surface only.
    X = np.concatenate([x for x, y in pairs])
    Y = np.concatenate([y for x, y in pairs])
    cx = np.median(X, 0)
    cy = np.median(Y, 0)
    extent = lambda x: max(
        float(
            np.linalg.norm(np.percentile(x, 95, axis=0) - np.percentile(x, 5, axis=0))
        ),
        1e-6,
    )
    d = extent(Y)
    s0 = d / extent(X)
    trees = [cKDTree(x) for x, y in pairs]

    def residual(v):
        r = Rotation.from_rotvec(v[:3]).as_matrix()
        s = np.exp(v[3])
        t = v[4:] * d
        out = [
            tree.query((y - t) @ r / s)[0] * s / d for tree, (_, y) in zip(trees, pairs)
        ]
        return np.concatenate(out + [np.array([0.03 * (v[3] - np.log(s0))])])

    lo = np.r_[[-np.inf] * 3, np.log(s0 / 4), [-np.inf] * 3]
    hi = np.r_[[np.inf] * 3, np.log(s0 * 4), [np.inf] * 3]
    candidates = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            r = np.eye(3)[:, perm] * signs
            if np.linalg.det(r) < 0:
                continue
            v = np.r_[
                Rotation.from_matrix(r).as_rotvec(), np.log(s0), (cy - s0 * r @ cx) / d
            ]
            opt = least_squares(
                residual, v, bounds=(lo, hi), loss="soft_l1", f_scale=0.03, max_nfev=25
            )
            candidates.append(opt)
    best = min(candidates, key=lambda o: o.cost)
    best = least_squares(
        residual, best.x, bounds=(lo, hi), loss="soft_l1", f_scale=0.03, max_nfev=100
    )
    v = best.x
    T = np.eye(4)
    T[:3, :3] = np.exp(v[3]) * Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[4:] * d
    return T, float(best.cost)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["native", "shared", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    native = json.loads(a.native.read_text())
    rgb, items, points, valid, K, up = shared_inputs(a.shared)
    masks = dict(items)
    rng = np.random.default_rng(42)
    pairs = []
    for o in native["objects"]:
        y = points[masks[o["id"]] & valid] * [1, -1, -1]
        if len(y) < 16:
            continue
        y = y[rng.choice(len(y), 256, replace=len(y) < 256)]
        x = sample(load_mesh(a.native.parent / o["path"], np.eye(4)), 4096, rng)
        pairs.append((x, y))
    if native["objects"] and not pairs:
        raise ValueError("No valid depth correspondences for MIDI calibration")
    T, cost = fit(pairs) if pairs else (np.eye(4), 0.0)
    save(
        a.output.parent / "alignment.json",
        {
            "matrix": T.tolist(),
            "cost": cost,
            "usable_instances": len(pairs),
            "method": "global labelled partial-surface Sim3 to predicted MoGe; no GT",
        },
    )
    save(
        a.output,
        {
            "coordinate_space": "gl_camera_metres",
            "K": K.tolist(),
            "image_size_wh": list(rgb.shape[:2][::-1]),
            "up": up,
            "objects": [dict(o, transform=T.tolist()) for o in native["objects"]],
        },
    )


if __name__ == "__main__":
    main()
