"""Two-pass MASt3R matching, robust 3D registration and inlier export."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from scene_web.common.constants import (
    MAST3R_COVERAGE_GRID,
    MAST3R_MIN_MASK_COVERAGE,
    MAST3R_SOFT_MASK_SIGMA_RATIO,
)
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.geometry.geometry_math import (
    CV_TO_GL,
    estimate_similarity_ransac,
    fit_similarity_umeyama,
    make_similarity_pose,
)
from scene_web.observations import prepare_observations


def crop_origin(lo, hi, length, extent):
    """Shift a crop inside the image, without padding."""
    return float(np.clip((lo + hi - extent) / 2, 0, length - extent))


def crop_for_matching(image, bbox, size):
    x0, y0, x1, y1 = bbox
    width, height = size
    if not (0 < width <= image.width and 0 < height <= image.height):
        raise ValueError("Matching crop must fit inside image")
    left = crop_origin(x0, x1, image.width, width)
    top = crop_origin(y0, y1, image.height, height)
    sx, sy = width / 512, height / 512
    crop = image.transform(
        (512, 512),
        Image.Transform.AFFINE,
        (sx, 0, left, 0, sy, top),
        resample=Image.Resampling.BILINEAR,
    )
    mapping = np.array(
        [
            [sx, 0, left + (sx - 1) / 2],
            [0, sy, top + (sy - 1) / 2],
            [0, 0, 1.0],
        ]
    )
    return crop, mapping


def box(mask):
    y, x = np.where(mask)
    return (x.min(), y.min(), x.max() + 1, y.max() + 1) if len(x) else None


def soft_target_multiply(render, mask, bbox):
    """Fade unobserved render regions toward white in camera pixel space."""
    sigma = max(
        1.0,
        MAST3R_SOFT_MASK_SIGMA_RATIO * np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]),
    )
    alpha = np.exp(-0.5 * (distance_transform_edt(~mask) / sigma) ** 2)
    rgb = np.asarray(render.convert("RGB"))
    return Image.fromarray(
        np.rint(rgb * alpha[..., None] + 255 * (1 - alpha[..., None])).astype(np.uint8)
    )


def pixel_indices(uv, shape):
    """Return safe array indices and a mask excluding out-of-image samples."""
    h, w = shape[:2]
    x, y = np.rint(uv).astype(int).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return np.clip(x, 0, w - 1), np.clip(y, 0, h - 1), valid


def mask_grid_coverage(mask, uv, grid=MAST3R_COVERAGE_GRID):
    """Count distinct inlier cells among cells containing foreground pixels."""
    yy, xx = np.where(mask)
    if not len(xx):
        return {"occupied": 0, "hit": 0, "ratio": 0.0}
    lo = np.array([xx.min(), yy.min()])
    span = np.array([xx.max(), yy.max()]) - lo + 1

    def cells(xy):
        ij = ((xy - lo) * grid // span).astype(int)
        return ij[:, 1] * grid + ij[:, 0]

    occupied = np.unique(cells(np.column_stack((xx, yy))))
    x, y, valid = pixel_indices(uv, mask.shape)
    valid &= mask[y, x]
    hit = np.unique(cells(np.column_stack((x[valid], y[valid]))))
    return {
        "occupied": len(occupied),
        "hit": len(hit),
        "ratio": float(len(hit) / len(occupied)),
    }


def uncrop(uv, mapping):
    return uv @ mapping[:2, :2].T + mapping[:2, 2]


class Matcher:
    """One model per process; source XYZ is always normalized mesh-local."""

    def __init__(self, spec, emit):
        from importlib import import_module

        import torch

        self.seed = spec["options"]["seed"]
        self.emit, self.torch = emit, torch
        self.device = "cuda"
        self.folder = Path(spec["directory"])
        root = Path(spec["root"])
        sys.path.insert(0, str(root / "third_party/mast3r"))
        import_module("mast3r.utils.path_to_dust3r")
        from dust3r.inference import inference
        from dust3r.utils.image import load_images
        from mast3r.fast_nn import fast_reciprocal_NNs
        from mast3r.model import AsymmetricMASt3R

        self.inference, self.load_images, self.nn = (
            inference,
            load_images,
            fast_reciprocal_NNs,
        )
        emit("Load MASt3R")
        self.model = (
            AsymmetricMASt3R.from_pretrained(
                str(
                    root
                    / "checkpoints/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
                )
            )
            .eval()
            .cuda()
            .requires_grad_(False)
        )
        self.assets = json.loads((self.folder / "geometry.json").read_text())["assets"]
        self.indices = {a["id"]: i for i, a in enumerate(self.assets)}
        with np.load(self.folder / "observations.npz") as obs:
            self.depth, self.valid, self.k = obs["depth"], obs["valid"], obs["K"]
        _, self.points, self.point_valid, _ = prepare_observations(spec)
        self.native_scale = np.array(self.points.shape[:2][::-1]) / np.array(
            self.depth.shape[::-1]
        )
        with np.load(self.folder / "instances.npz") as data:
            self.masks = data["masks"].astype(bool, copy=False)
        with Image.open(self.folder / "reference.png") as image:
            self.image = np.asarray(image.convert("RGB"))

    def match_pixels(self, source, target):
        # Keep the official DUSt3R loader, including its normalization convention.
        paths = [
            self.folder / name for name in ("match-render.png", "match-target.png")
        ]
        for image, path in zip((source, target), paths):
            image.save(path)
        images = self.load_images(
            [str(p) for p in paths], size=512, square_ok=True, verbose=False
        )
        if any(tuple(v["img"].shape[-2:]) != (512, 512) for v in images):
            raise ValueError("MASt3R changed square coordinates")
        torch = self.torch
        with torch.inference_mode():
            out = self.inference(
                [tuple(images)], self.model, self.device, batch_size=1, verbose=False
            )
            aa, bb = self.nn(
                out["pred1"]["desc"][0],
                out["pred2"]["desc"][0],
                subsample_or_initxy1=8,
                device=self.device,
                dist="dot",
                block_size=4096,
            )

            def array(x):
                return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

            aa, bb = (array(v).astype(int).reshape(-1, 2) for v in (aa, bb))
            # Reject invalid descriptor indices before indexing confidence maps.
            keep = ((aa >= 0) & (aa < 512) & (bb >= 0) & (bb < 512)).all(axis=1)
            aa, bb = aa[keep], bb[keep]
            c1, c2 = (array(out[key]["desc_conf"][0]) for key in ("pred1", "pred2"))
            weights = np.sqrt(
                np.maximum(c1[aa[:, 1], aa[:, 0]], 0)
                * np.maximum(c2[bb[:, 1], bb[:, 0]], 0)
            )
        return aa, bb, weights

    def lift_matches(self, suv, uv, reference_xyz, reference_hit, target):
        mask, valid_depth = target
        sx, sy, source_ok = pixel_indices(suv, reference_hit.shape)
        xi, yi, target_ok = pixel_indices(uv, mask.shape)
        x = reference_xyz[sy, sx]
        valid = (
            source_ok
            & target_ok
            & reference_hit[sy, sx]
            & np.isfinite(x).all(1)
            & mask[yi, xi]
            & valid_depth[yi, xi]
        )
        native_uv = (uv + 0.5) * self.native_scale - 0.5
        nx, ny, native_ok = pixel_indices(native_uv, self.points.shape)
        valid &= native_ok & self.point_valid[ny, nx]
        y = self.points[ny, nx]
        p = (np.stack((nx, ny), axis=-1) + 0.5) / self.native_scale - 0.5
        valid &= np.isfinite(y).all(1) & (y[:, 2] > 0)
        return x, y, p, valid

    def one(self, aid, *, second=False):
        folder, ai = self.folder, self.indices[aid]
        asset = self.assets[ai]
        if asset.get("kind") == "plane":
            raise ValueError("Structural planes are not matched")
        pair_path = (
            folder
            / f"{aid}-{'correspondence' if second else 'first-correspondence'}.npz"
        )
        pair_path.unlink(missing_ok=True)
        pass_name = "second" if second else "first"
        debug = None
        if not benchmark_enabled():
            debug = {
                key: f"{aid}-mast3r-{pass_name}-{key}.{ext}"
                for key, ext in (
                    ("source", "png"),
                    ("target", "png"),
                    ("pairs", "png"),
                    ("meta", "json"),
                )
            }
            debug["meta"] = f"{aid}-mast3r-{pass_name}-debug.json"
            for name in debug.values():
                (folder / name).unlink(missing_ok=True)
        failed = {"pose": None, "inliers": 0, "status": "matching_failed"}
        mask, image = self.masks[ai], self.image
        target = (mask, self.valid)
        suffix = "-refined-camera" if second else "-aligned-camera"
        aligned = folder / f"{aid}{suffix}.png"
        aligned_xyz = folder / f"{aid}{suffix}.npz"
        target_box = box(mask)
        if target_box is None or not aligned.is_file() or not aligned_xyz.is_file():
            return failed, None
        with np.load(aligned_xyz) as data:
            reference_xyz, reference_hit = data["xyz"], data["hit"].astype(bool)
        source_box = box(reference_hit)
        if source_box is None:
            return failed, None
        side = 1.15 * max(
            b[2 + j] - b[j] for b in (source_box, target_box) for j in (0, 1)
        )
        isolated = Image.fromarray(
            np.where(mask[..., None], image, 255).astype(np.uint8)
        )
        fixed_scale = None if second else float(asset["normalized_pose"]["scale"])
        with Image.open(aligned) as image:
            if image.size != isolated.size:
                raise ValueError(
                    "Matching render and observation must share image dimensions"
                )
            crop_size = (min(side, image.width), min(side, image.height))
            target_crop, target_mapping = crop_for_matching(
                isolated, target_box, crop_size
            )
            source = (
                soft_target_multiply(image, mask, target_box)
                if second
                else image.convert("RGB")
            )
            source_crop, source_mapping = crop_for_matching(
                source, source_box, crop_size
            )
        if debug is not None:
            source_crop.save(folder / debug["source"])
            target_crop.save(folder / debug["target"])
        self.emit(f"MASt3R pass {2 if second else 1}: {asset['name']}")
        aa, bb, weights = self.match_pixels(source_crop, target_crop)
        source_uv = uncrop(aa, source_mapping)
        target_uv = uncrop(bb, target_mapping)
        x, y, p, valid = self.lift_matches(
            source_uv,
            target_uv,
            reference_xyz,
            reference_hit,
            target,
        )
        valid &= np.isfinite(weights) & (weights > 0)
        self.emit(f"MASt3R {aid}: {len(aa)} raw -> {int(valid.sum())} valid")
        x, y, p, weights = (v[valid] for v in (x, y, p, weights))
        result = estimate_similarity_ransac(
            x,
            y,
            p,
            weights,
            self.k,
            self.seed + ai * 98 + int(second),
            device=self.device,
            fixed_scale=fixed_scale,
        )
        canvas = Image.new("RGB", (1024, 512), "white")
        canvas.paste(source_crop, (0, 0))
        canvas.paste(target_crop, (512, 0))
        if result is None:
            if debug is not None:
                canvas.save(folder / debug["pairs"])
                save_json(
                    folder / debug["meta"],
                    {
                        "status": "matching_failed",
                        "source_box": source_box,
                        "target_box": target_box,
                        "crop_size_wh": list(crop_size),
                        "fixed_scale": fixed_scale,
                        "soft_mask_sigma_ratio": MAST3R_SOFT_MASK_SIGMA_RATIO
                        if second
                        else None,
                        "raw_matches": len(aa),
                        "valid_matches": len(x),
                        "inliers": 0,
                    },
                )
            self.emit(f"MASt3R {aid}: RANSAC failed")
            return failed, canvas

        ids = np.asarray(result.pop("inlier_indices"), int)
        coverage = {
            "source": mask_grid_coverage(reference_hit, source_uv[valid][ids]),
            "target": mask_grid_coverage(mask, target_uv[valid][ids]),
            "threshold": MAST3R_MIN_MASK_COVERAGE,
            "grid": MAST3R_COVERAGE_GRID,
        }
        result["mask_coverage"] = coverage
        accepted = (
            min(coverage[k]["ratio"] for k in ("source", "target"))
            >= MAST3R_MIN_MASK_COVERAGE
        )
        self.emit(f"MASt3R {aid}: mask coverage {coverage}")
        draw = ImageDraw.Draw(canvas)
        a, b = aa[valid][ids], bb[valid][ids]
        for q in np.linspace(0, len(ids) - 1, min(40, len(ids)), dtype=int):
            draw.line(
                (*map(int, a[q]), int(b[q, 0]) + 512, int(b[q, 1])),
                fill=(255, 80, 60),
                width=1,
            )
        if not accepted:
            if debug is not None:
                canvas.save(folder / debug["pairs"])
                save_json(
                    folder / debug["meta"],
                    {
                        "status": "mask_coverage_failed",
                        "source_box": source_box,
                        "target_box": target_box,
                        "crop_size_wh": list(crop_size),
                        "fixed_scale": fixed_scale,
                        "soft_mask_sigma_ratio": MAST3R_SOFT_MASK_SIGMA_RATIO
                        if second
                        else None,
                        "raw_matches": len(aa),
                        "valid_matches": int(valid.sum()),
                        "inliers": len(ids),
                        "mask_coverage": coverage,
                    },
                )
            return dict(failed, reason="mask_coverage_failed", ransac=result), canvas
        w = np.asarray(result.pop("inlier_weights"), np.float32)
        x, y, p = x[ids], y[ids], p[ids]
        # RANSAC internally refines with residual-dependent weights. Refit once
        # with the exported weights so GD starts at their exact LS solution.
        torch = self.torch
        with torch.no_grad():
            tensors = [
                torch.as_tensor(v, dtype=torch.float32, device=self.device)[None]
                for v in (x, y, w)
            ]
            _, ok, t, r, scale = fit_similarity_umeyama(
                *tensors, return_components=True, fixed_scale=fixed_scale
            )
        if not bool(ok[0]):
            if debug is not None:
                canvas.save(folder / debug["pairs"])
                save_json(
                    folder / debug["meta"],
                    {
                        "status": "umeyama_failed",
                        "source_box": source_box,
                        "target_box": target_box,
                        "crop_size_wh": list(crop_size),
                        "fixed_scale": fixed_scale,
                        "soft_mask_sigma_ratio": MAST3R_SOFT_MASK_SIGMA_RATIO
                        if second
                        else None,
                        "raw_matches": len(aa),
                        "valid_matches": len(aa[valid]),
                        "inliers": len(ids),
                    },
                )
            return failed, canvas
        cv_to_gl = CV_TO_GL[:3, :3]
        pose = make_similarity_pose(
            cv_to_gl @ t[0].cpu().numpy(),
            cv_to_gl @ r[0].cpu().numpy(),
            float(scale[0]),
        )
        if second or os.environ.get("SCENE_WATCH", "1").lower() not in {
            "0",
            "false",
            "off",
        }:
            np.savez_compressed(
                pair_path,
                xyz=x.astype(np.float32),
                target_xyz=(y @ cv_to_gl.T).astype(np.float32),
                target_uv=p.astype(np.float32),
                pixel_scale=np.float32(
                    np.hypot(
                        target_box[2] - target_box[0], target_box[3] - target_box[1]
                    )
                ),
                weights=w,
            )
        if debug is not None:
            canvas.save(folder / debug["pairs"])
            save_json(
                folder / debug["meta"],
                {
                    "status": "success",
                    "mask_coverage": coverage,
                    "source_box": source_box,
                    "target_box": target_box,
                    "crop_size_wh": list(crop_size),
                    "fixed_scale": fixed_scale,
                    "soft_mask_sigma_ratio": MAST3R_SOFT_MASK_SIGMA_RATIO
                    if second
                    else None,
                    "raw_matches": len(aa),
                    "valid_matches": len(aa[valid]),
                    "inliers": len(ids),
                },
            )
        self.emit(f"MASt3R {aid}: {len(ids)} inliers")
        return {
            "pose": pose,
            "inliers": len(ids),
            "status": "success",
            "ransac": result,
        }, canvas


def match(spec, emit):
    """Both matching passes on original observations, before insertion order."""
    folder = Path(spec["directory"])
    assets = json.loads((folder / "geometry.json").read_text())["assets"]
    objects = [a for a in assets if a.get("kind") != "plane"]
    output, debug = {}, []
    if objects:
        matcher = Matcher(spec, emit)
        for a in objects:
            record, canvas = matcher.one(a["id"])
            output[a["id"]] = record
            if canvas is not None and not benchmark_enabled():
                debug.append((a["name"], canvas))
    save_json(folder / "matched.json", output)
    if debug:
        width, height = 280, 180
        grid = Image.new(
            "RGB", (2 * width, ((len(debug) + 1) // 2) * height), "#171d1a"
        )
        draw = ImageDraw.Draw(grid)
        for i, (label, pair) in enumerate(debug):
            pair.thumbnail((width - 12, height - 35))
            x, y = (i % 2) * width, (i // 2) * height
            grid.paste(pair, (x + 6, y + 28))
            draw.text((x + 6, y + 8), label[:42], fill="white")
        grid.save(folder / "matches.png")

    second = {}
    if objects:
        # Rendering belongs to the assembly environment, not MASt3R's environment.
        matcher.torch.cuda.empty_cache()
        root = Path(spec["root"])
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        subprocess.run(
            [
                env.get("SCENE_ASSEMBLY_PYTHON", "/venv/scene-assembly/bin/python"),
                "-u",
                str(root / "scene_web/worker_auto.py"),
                str(folder / "request.json"),
                "render_refined",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        for a in objects:
            aid = a["id"]
            record, canvas = matcher.one(aid, second=True)
            second[aid] = record
            if canvas is not None and not benchmark_enabled():
                canvas.save(folder / f"{aid}-matches-second.png")
            if not benchmark_enabled():
                save_json(folder / f"{aid}-mast3r-second.json", record)
    save_json(folder / "second-matched.json", second)
