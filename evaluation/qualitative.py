"""Render a geometry-only comparison panel from completed predictions."""

import argparse
import colorsys
from pathlib import Path

import numpy as np
from benchmark import DEFAULT_ROOT, METHODS
from evaluate import load_prediction
from metrics import _ray_scene
from PIL import Image, ImageDraw, ImageFont
from prepare import ROOT, INPUTS


def render(path, size=512):
    import open3d as o3d

    doc, solids, structures = load_prediction(path)
    solids = solids + structures
    w, h = doc["image_size_wh"]
    scale = min(size / w, size / h)
    W, H = max(1, round(w * scale)), max(1, round(h * scale))
    sx, sy = W / w, H / h
    K = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ np.array(
        doc["K"]
    )
    out = np.full((H, W, 3), 247, np.uint8)
    if solids:
        scene = _ray_scene([m for _, m in solids])
        palette = (
            np.array(
                [
                    colorsys.hsv_to_rgb((i * 0.618) % 1, 0.42, 0.88)
                    for i in range(len(solids))
                ]
            )
            * 255
        )
        for start in range(0, H, 64):
            end = min(H, start + 64)
            v, u = np.mgrid[start:end, :W]
            d = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T * [1, -1, -1]
            rays = np.concatenate([np.zeros_like(d), d], -1)
            hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
            ids = hit["geometry_ids"].numpy()
            ok = np.isfinite(hit["t_hit"].numpy()) & (ids < len(solids))
            norm = hit["primitive_normals"].numpy()
            shade = 0.42 + 0.58 * np.abs(norm @ np.array([0.3, 0.5, 0.8124]))
            out[start:end][ok] = np.clip(
                palette[ids[ok]] * shade[ok, None], 0, 255
            ).astype(np.uint8)
    return Image.fromarray(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--room", required=True)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument(
        "--extra", nargs=2, action="append", default=[], metavar=("LABEL", "IMAGE")
    )
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    panels = [("Input RGB", Image.open(a.inputs / a.room / "rgb.png").convert("RGB"))]
    for m in a.methods:
        path = a.root / "runs" / m / a.room / "prediction.json"
        if not (path.parent / "stage-complete.json").exists():
            print("Missing:", m)
            continue
        im = render(path)
        im.save(a.output / f"{m}.png")
        panels.append((m, im))
    for label, file in a.extra:
        panels.append((label, Image.open(file).convert("RGB")))
    cols = min(3, len(panels))
    tile = 384
    canvas = Image.new(
        "RGB", (cols * tile, ((len(panels) + cols - 1) // cols) * (tile + 34)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, im) in enumerate(panels):
        x = (i % cols) * tile
        y = (i // cols) * (tile + 34)
        im.thumbnail((tile - 12, tile - 12))
        canvas.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        draw.text((x + 12, y + tile), name, fill="black", font=font)
    canvas.save(a.output / "comparison.png")


if __name__ == "__main__":
    main()
