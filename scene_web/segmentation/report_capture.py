"""Report-only snapshots of actual segmentation search states.

All scalar maps share a fixed [0,1] colour scale. Downsampling is for
visualization only; never feed these images back into segmentation.
"""

import os
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAX_SIDE = 960
PALETTE = np.array(
    [[32, 26, 79], [57, 83, 143], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float
)


def font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def heatmap(values):
    values = np.clip(np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
    rgb = np.stack(
        [
            np.interp(values, np.linspace(0, 1, len(PALETTE)), PALETTE[:, i])
            for i in range(3)
        ],
        -1,
    ).astype(np.uint8)
    return Image.fromarray(rgb)


class ReportCapture:
    def __init__(self, folder, image):
        self.enabled = os.environ.get("SCENE_WATCH", "1").lower() not in {
            "0",
            "false",
            "off",
        }
        self.folder = Path(folder)
        self.image = image.convert("RGB")
        w, h = image.size
        ratio = min(1.0, MAX_SIDE / max(w, h))
        self.size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        self.rgb = (
            np.array(self.image.resize(self.size, Image.Resampling.LANCZOS))
            if self.enabled
            else None
        )
        self.sx, self.sy = self.size[0] / w, self.size[1] / h

    def save(self, name, image):
        path = self.folder / f"report-{name}.png"
        tmp = path.with_suffix(".tmp")
        image.save(tmp, format="PNG")
        tmp.replace(path)

    def small(self, value):
        # Copy only displayed samples from GPU, not entire native-resolution maps.
        if hasattr(value, "detach"):
            import torch

            h, w = value.shape
            ix = torch.as_tensor(
                np.minimum(
                    w - 1,
                    np.floor((np.arange(self.size[0]) + 0.5) * w / self.size[0]).astype(
                        int
                    ),
                ),
                device=value.device,
            )
            iy = torch.as_tensor(
                np.minimum(
                    h - 1,
                    np.floor((np.arange(self.size[1]) + 0.5) * h / self.size[1]).astype(
                        int
                    ),
                ),
                device=value.device,
            )
            return value.detach()[iy[:, None], ix[None, :]].cpu().numpy()
        a = np.asarray(value)
        return np.asarray(
            Image.fromarray(a).resize(self.size, Image.Resampling.NEAREST)
        )

    def selected(self, name, selected):
        if not self.enabled:
            return
        rgb = self.rgb.copy()
        for row in selected:
            m = self.small(row["mask"]).astype(bool)
            # Stable colour per candidate, regardless of later ownership changes.
            color = np.random.default_rng(42 + row["candidate_id"]).integers(75, 240, 3)
            rgb[m] = (0.38 * rgb[m] + 0.62 * color).astype(np.uint8)
        self.save(name, Image.fromarray(rgb))

    def mask(self, name, mask):
        if not self.enabled:
            return
        self.save(name, Image.fromarray(self.small(mask).astype(np.uint8) * 255))

    def maps(self, prefix, available, priority, density, point=None, growth=None):
        if not self.enabled:
            return
        a = self.small(available).astype(bool)
        p = self.small(priority).astype(np.float32)
        d = self.small(density).astype(np.float32)
        score = np.where(a, p * d, 0.0)
        self.save(prefix + "-available", Image.fromarray(a.astype(np.uint8) * 255))
        self.save(prefix + "-priority", heatmap(p))
        self.save(prefix + "-density", heatmap(d))
        self.save(prefix + "-score", heatmap(score))
        if point is not None:
            x, y = point[0] * self.sx, point[1] * self.sy
            marked = heatmap(score)
            pen = ImageDraw.Draw(marked)
            r = max(4, round(min(self.size) * 0.012))
            pen.ellipse((x - r, y - r, x + r, y + r), outline="white", width=3)
            pen.line((x - r * 1.5, y, x + r * 1.5, y), fill="white", width=2)
            pen.line((x, y - r * 1.5, x, y + r * 1.5), fill="white", width=2)
            self.save(prefix + "-peak", marked)
            if growth is None:
                rgb = Image.fromarray(self.rgb.copy())
                pen = ImageDraw.Draw(rgb)
                pen.ellipse(
                    (x - r, y - r, x + r, y + r),
                    fill="#21df83",
                    outline="white",
                    width=2,
                )
                self.save(prefix + "-prompt", rgb)
        if growth:
            # Show actual accepted boxes (first / intermediate / final), not invented steps.
            canvas = heatmap(score)
            raw = Image.fromarray(self.rgb.copy())
            draw, rawdraw = ImageDraw.Draw(canvas), ImageDraw.Draw(raw)
            indices = sorted(set([0, len(growth) // 2, len(growth) - 1]))
            for j in indices:
                x0, y0, x1, y1 = growth[j]["box"]
                xy = (x0 * self.sx, y0 * self.sy, x1 * self.sx - 1, y1 * self.sy - 1)
                draw.rectangle(
                    xy,
                    outline="white" if j == len(growth) - 1 else "#edaa65",
                    width=3 if j == len(growth) - 1 else 1,
                )
            x0, y0, x1, y1 = growth[-1]["box"]
            rawdraw.rectangle(
                (x0 * self.sx, y0 * self.sy, x1 * self.sx - 1, y1 * self.sy - 1),
                outline="#ffb54a",
                width=3,
            )
            self.save(prefix + "-growth", canvas)
            self.save(prefix + "-crop-location", raw)
            self.save(prefix + "-crop", self.image.crop((x0, y0, x1, y1)))

    def priority_after(self, prefix, priority):
        if not self.enabled:
            return
        self.save(prefix + "-priority-after", heatmap(self.small(priority)))

    def tags(self, prefix, box, native, fresh):
        if not self.enabled:
            return
        crop = self.image.crop(tuple(box))
        crop.thumbnail((600, 480), Image.Resampling.LANCZOS)
        f = font(18)
        lines = (
            ["RAM++ native tags"]
            + textwrap.wrap(", ".join(native) or "(none)", 52)
            + ["", "New non-structural SAM 3 prompts"]
            + textwrap.wrap(", ".join(fresh) or "(none)", 52)
        )
        width = crop.width + 650
        height = max(crop.height + 40, 30 + 25 * len(lines))
        out = Image.new("RGB", (width, height), "white")
        out.paste(crop, (12, 20))
        draw = ImageDraw.Draw(out)
        for i, line in enumerate(lines):
            draw.text((crop.width + 30, 16 + 25 * i), line, fill="#192b39", font=f)
        self.save(prefix + "-tags", out)
