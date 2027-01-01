"""Read-only catalogue of report-ready 2D images for one reconstruction run.

Only explicitly recognized artifacts are served. Derived pictures use cached
arrays/metadata and never rerun a network or modify the run.
"""

import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scene_web.segmentation.report_capture import font, heatmap
from scene_web.web.observation_previews import (
    contact_preview,
    depth_preview,
    png,
    reference_preview,
)

ASSET = r"(?:object|plane)_\d+"
CAPTURE = re.compile(
    r"report-(?:ram-(?:\d{2}|stop|final)|residual-(?:\d{3}|initial|final)|semantic|structure)-(?:available|priority|density|score|peak|prompt|growth|crop-location|crop|priority-after|tags|selected|semantic-union|accepted-mask|floor|ground|wall|ceiling|reserved|fitted)\.png"
)
MATCH = re.compile(
    r"("
    + ASSET
    + r")-(mast3r-(?:first|second)-(?:source|target|pairs)|aligned-camera|refined-camera|matches-second)\.png"
)
GROUPS = (
    "01 · Input and depth",
    "02 · RAM++ and SAM 3",
    "03 · Residual point prompts",
    "04 · Structures and contact",
    "05 · Individual objects",
    "06 · MASt3R matching",
    "07 · Geometry / SDF",
    "08 · Order and local reference",
    "09 · Assembly and output",
)
LIMIT = 256 * 1024 * 1024
FILE_LIMIT = 48 * 1024 * 1024


def read(folder, name, default=None):
    try:
        return json.loads((folder / name).read_text())
    except (OSError, ValueError):
        return default


def safe_file(folder, name):
    p = folder / name
    return p.is_file() and not p.is_symlink() and p.resolve().parent == folder.resolve()


def mask_folder(folder, render=False):
    name = "instances.npz" if render else "auto-masks.npz"
    backup = folder / "before-assembly"
    return (
        backup
        if safe_file(backup, name) and safe_file(backup, "auto-objects.json")
        else folder
    )


def assets(folder):
    return read(mask_folder(folder), "auto-objects.json", []) or []


def catalogue(folder):
    folder = Path(folder)
    out = {}

    def add(name, group, label, mode="file", args=(), note=""):
        if mode == "file" and not safe_file(folder, name):
            return
        out[name] = {
            "name": name,
            "group": GROUPS[group],
            "label": label,
            "mode": mode,
            "args": args,
            "note": note,
        }

    for n, label in [
        ("media.png", "Original RGB"),
        ("reference.png", "Render-resolution RGB"),
    ]:
        add(n, 0, label)
    if safe_file(folder, "geometry.npz"):
        add(
            "moge-depth.png",
            0,
            "MoGe-2 depth",
            "depth",
            note="Yellow near, purple far; 2–98 percentile display range.",
        )
        add(
            "moge-normal.png",
            0,
            "MoGe-2 normal map",
            "normal",
            note="Native MoGe normal components mapped from [-1,1] to RGB.",
        )
        add("moge-valid.png", 0, "MoGe-2 valid-depth mask", "valid")
    for name, label in [
        ("instances.png", "Final segmentation"),
        ("debug-selected.png", "Selected masks and instance IDs"),
        ("debug-candidates.jpg", "Raw SAM 3 candidate sheet"),
        ("debug-queries.png", "All RAM crops and residual point prompts"),
    ]:
        add(name, 1, label)
    suffixes = {
        "available": "Uncovered / available pixels",
        "priority": "Search priority before query",
        "density": "Gaussian residual density",
        "score": "Density × priority (eligible pixels)",
        "peak": "Selected maximum-score point",
        "prompt": "Actual SAM 3 point prompt on RGB",
        "growth": "Accepted crop growth (initial / intermediate / final)",
        "crop-location": "Selected crop on RGB",
        "crop": "Exact RGB crop passed to RAM++",
        "priority-after": "Priority after suppression / crop exclusion",
        "tags": "Actual native tags and new SAM 3 prompts",
        "selected": "Selected object masks after query",
        "semantic-union": "Reserved semantic surface union",
        "accepted-mask": "Accepted residual mask",
        "reserved": "Reserved structural pixels",
        "fitted": "Fitted structural masks",
    }
    for p in sorted(folder.glob("report-*.png")):
        if not CAPTURE.fullmatch(p.name):
            continue
        stem = p.stem.removeprefix("report-")
        group = (
            1 if stem.startswith("ram-") else 2 if stem.startswith("residual-") else 3
        )
        if group in (1, 2):
            prefix, round_id, kind = stem.split("-", 2)
            label = f"{'RAM' if group == 1 else 'Point'} {round_id} · {suffixes.get(kind, kind)}"
        else:
            label = stem.replace("-", " ").capitalize()
        note = (
            "Fixed colour scale [0,1]; purple low, yellow high. Images sampled to max 960 px for display."
            if stem.endswith(
                (
                    "-priority",
                    "-priority-after",
                    "-density",
                    "-score",
                    "-peak",
                    "-growth",
                )
            )
            else ""
        )
        add(p.name, group, label, note=note)
    for n, label in [
        ("unresolved.png", "Final unresolved mask"),
        ("debug-residual-ignored.png", "Accumulated residual suppression"),
    ]:
        add(n, 2, label)
    if safe_file(folder, "residual-debug.npz"):
        for key in (
            "available",
            "density",
            "priority",
            "score",
            "semantic_reserved",
            "unresolved",
        ):
            add(
                f"residual-cache-{key}.png",
                2,
                f"Final saved map · {key}",
                "residual",
                (key,),
                "From final residual-debug.npz; not an earlier search state.",
            )
    add("search-colour-legend.png", 2, "Search map colour scale", "legend")
    add("debug-structures.png", 3, "Fitted structural masks on RGB")
    add("contact-evidence.png", 3, "Contact diagnostic sheet")
    doc = read(folder, "contact-evidence-debug.json", {}) or {}
    if safe_file(mask_folder(folder), "auto-masks.npz"):
        ids = {r["id"] for r in assets(folder)}
        for index, row in enumerate(doc.get("candidates", [])):
            if row.get("a") in ids and row.get("b") in ids:
                add(
                    f"contact-{index:04d}.png",
                    3,
                    f"{row['a']} ↔ {row['b']} · {row['decision']} · {row['score']:.3g}",
                    "contact",
                    (index,),
                    "Green: A→B distance-test samples, not proof of physical contact.",
                )
                add(
                    f"contact-{index:04d}-regions.png",
                    3,
                    f"{row['a']} ↔ {row['b']} · candidate regions",
                    "contact-regions",
                    (index,),
                    "Actual valid masked regions within the other mask’s dilation radius.",
                )
    for r in assets(folder) if safe_file(mask_folder(folder), "auto-masks.npz") else []:
        aid = r.get("id", "")
        if not re.fullmatch(ASSET, aid):
            continue
        for kind, label in [
            ("mask", "Binary mask"),
            ("crop", "Masked RGB crop"),
            ("overlay", "Mask overlay"),
        ]:
            add(
                f"{aid}-report-{kind}.png", 4, f"{aid} · {label}", "object", (aid, kind)
            )
    for p in sorted(folder.iterdir()):
        m = MATCH.fullmatch(p.name)
        if m:
            add(p.name, 5, f"{m[1]} · {m[2].replace('-', ' ')}")
    add("matches.png", 5, "MASt3R first-pass match sheet")
    for p in sorted(folder.glob("*-geometry.npz")):
        aid = p.name.removesuffix("-geometry.npz")
        if re.fullmatch(ASSET, aid) and safe_file(folder, p.name):
            add(
                f"{aid}-sdf-slices.png",
                6,
                f"{aid} · central SDF slices",
                "sdf",
                (aid,),
                "Actual cached SDF in grid basis (may be OBB); negative red, positive blue; normalized mesh units.",
            )
    if safe_file(folder, "initialization.json"):
        add(
            "bottom-height-order.png", 7, "Fixed bottom-height insertion order", "order"
        )
    ref = read(folder, "support-reference.json", {}) or {}
    for index, (aid, parent) in enumerate(ref.get("parents", {}).items()):
        if re.fullmatch(ASSET, aid):
            add(
                f"{aid}-reference-selection.png",
                7,
                f"{parent or 'Camera'} → {aid}",
                "reference",
                (index,),
            )
    for p in sorted(folder.glob("*-mapped-target.npz")):
        aid = p.name.removesuffix("-mapped-target.npz")
        if (
            re.fullmatch(ASSET, aid)
            and safe_file(folder, p.name)
            and safe_file(mask_folder(folder, True), "instances.npz")
        ):
            add(
                f"{aid}-target-comparison.png",
                7,
                f"{aid} · original vs mapped target mask",
                "mapped-mask",
                (aid,),
                "Mapped mask contains projected depth samples, not a newly segmented silhouette.",
            )
            if safe_file(folder, f"{aid}-correspondence.npz") and safe_file(
                folder, f"{aid}-reference-correspondence.npz"
            ):
                add(
                    f"{aid}-target-points.png",
                    7,
                    f"{aid} · original vs mapped target points",
                    "mapped-points",
                    (aid,),
                    "Same stored inliers before/after reference correction; display subsampling only.",
                )
    events = read(folder, "sequential-debug.json", []) or []
    for event in events:
        aid = event.get("id", "")
        if re.fullmatch(ASSET, aid) and event.get("final_bbox_gate", {}).get(
            "verified"
        ):
            add(
                f"{aid}-size-gate.png",
                8,
                f"{aid} · final size gate ({'accepted' if event.get('accepted') else 'excluded'})",
                "gate",
                (aid,),
            )
    for name, label in [
        ("sam3d.png", "SAM 3D layout (retained assets)"),
        ("layout.png", "First-pass MASt3R layout (retained assets)"),
        ("preview.png", "Final scene (camera view)"),
        ("live-preview.png", "Latest assembly preview"),
    ]:
        add(name, 8, label)
    if safe_file(folder, "predicted_masks.npz"):
        for r in read(folder, "auto-objects.json", []) or []:
            aid = r.get("id", "")
            if re.fullmatch(ASSET, aid):
                add(
                    f"{aid}-final-mask-comparison.png",
                    8,
                    f"{aid} · observed vs final visible mask",
                    "final-mask",
                    (aid,),
                )
    trace = read(folder, "trace-index.json", []) or []
    for row in trace:
        name = row.get("image", "")
        if re.fullmatch(r"trace-\d{5,}\.jpg", name):
            step = row.get("detail", {}).get("step")
            add(
                name,
                8,
                f"Frame {row.get('frame')} · {row.get('asset')} · {row.get('phase')}"
                + (f" · step {step}" if step is not None else ""),
            )
    # Legacy runs may have trace images but no index (e.g. resumed Finalize).
    for p in sorted(folder.glob("trace-*.jpg")):
        if re.fullmatch(r"trace-\d{5,}\.jpg", p.name) and p.name not in out:
            add(p.name, 8, p.stem)
    return out


def load_mask(folder, aid, render=False):
    source = mask_folder(folder, render)
    rows = read(source, "auto-objects.json", [])
    idx = next((i for i, r in enumerate(rows) if r["id"] == aid), None)
    if idx is None:
        raise KeyError(aid)
    with np.load(
        source / ("instances.npz" if render else "auto-masks.npz"), allow_pickle=False
    ) as d:
        return d["masks"][idx].astype(bool)


def rgb_for(folder, shape):
    with Image.open(folder / "media.png") as im:
        return np.array(
            im.convert("RGB").resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        )


def overlay(rgb, mask, color):
    a = rgb.copy()
    a[mask] = (0.42 * a[mask] + 0.58 * np.asarray(color)).astype(np.uint8)
    return Image.fromarray(a)


def panel(images, labels, title=None, max_side=850):
    tiles = []
    for im in images:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        tiles.append(im)
    w = max(im.width for im in tiles) + 24
    h = max(im.height for im in tiles) + 54
    out = Image.new("RGB", (w * len(tiles), h + (42 if title else 0)), "white")
    d = ImageDraw.Draw(out)
    top = 42 if title else 0
    if title:
        d.text((12, 10), title, font=font(21), fill="#192b39")
    for i, (im, label) in enumerate(zip(tiles, labels)):
        x = i * w
        d.text((x + 12, top + 8), label, font=font(17), fill="#192b39")
        out.paste(im, (x + 12, top + 36))
    return out


def object_image(folder, aid, kind):
    m = load_mask(folder, aid)
    rgb = rgb_for(folder, m.shape)
    if kind == "mask":
        return Image.fromarray(m.astype(np.uint8) * 255)
    if kind == "overlay":
        return overlay(rgb, m, [35, 161, 224])
    y, x = np.where(m)
    if not len(x):
        raise ValueError("Empty mask")
    rgb[~m] = 255
    return Image.fromarray(rgb[y.min() : y.max() + 1, x.min() : x.max() + 1])


def contact_regions(folder, idx):
    from scipy.ndimage import distance_transform_edt

    from scene_web.common.constants import DEFAULT_CONTACT_PIXEL_RATIO

    row = read(folder, "contact-evidence-debug.json", {})["candidates"][idx]
    ma, mb = load_mask(folder, row["a"]), load_mask(folder, row["b"])
    opts = read(folder, "request.json", {}).get("options", {})
    with np.load(folder / "geometry.npz", allow_pickle=False) as g:
        p = g["points"]
        valid = g["mask"].astype(bool) & np.isfinite(p).all(-1) & (p[..., 2] > 0)
    radius = max(
        4.0,
        opts.get("contact_pixel_ratio", DEFAULT_CONTACT_PIXEL_RATIO) * min(ma.shape),
    )
    a = ma & (distance_transform_edt(~mb) <= radius) & valid
    b = mb & (distance_transform_edt(~ma) <= radius) & valid
    rgb = rgb_for(folder, ma.shape)
    base = np.asarray(overlay(rgb, ma, [240, 160, 35])).copy()
    base = np.asarray(overlay(base, mb, [30, 145, 230])).copy()
    region = np.full((*ma.shape, 3), 245, np.uint8)
    region[a] = [240, 160, 35]
    region[b] = [30, 145, 230]
    return panel(
        [Image.fromarray(base), Image.fromarray(region)],
        ["Selected masks", "Valid dilated-neighbour regions"],
        f"{row['a']} / {row['b']} · radius {radius:.2f} px",
    )


def order_image(folder):
    doc = read(folder, "initialization.json", {})
    order = doc["order"]
    rows = doc["records"]
    out = Image.new("RGB", (940, max(130, 84 + 34 * len(order))), "white")
    d = ImageDraw.Draw(out)
    d.text(
        (20, 15),
        "Insertion order · initial mesh bottom height",
        font=font(24),
        fill="#192b39",
    )
    if not order:
        return out
    vals = np.array([rows[a]["bottom_height"] for a in order])
    lo, hi = vals.min(), vals.max()
    span = max(hi - lo, 1e-8)
    for i, (aid, val) in enumerate(zip(order, vals)):
        y = 65 + i * 34
        d.text((20, y), f"{i + 1:02d}   {aid}", font=font(18), fill="#192b39")
        d.line((300, y + 12, 800, y + 12), fill="#d6dce1", width=2)
        x = 300 + 500 * (val - lo) / span
        d.ellipse((x - 5, y + 7, x + 5, y + 17), fill="#2577a6")
        d.text((817, y), f"{val:.3f} m", font=font(16), fill="#192b39")
    return out


def sdf_image(folder, aid):
    with np.load(folder / f"{aid}-geometry.npz", allow_pickle=False) as z:
        field = z["sdf"]
        pitch = float(z["pitch"])
        origin = z["origin"]
    # All three panels share a robust symmetric clipping range; never change sign.
    lim = max(float(np.percentile(np.abs(field), 90)), pitch, 1e-8)
    images = []
    labels = []
    for axis in range(3):
        index = field.shape[axis] // 2
        a = np.flipud(np.take(field, index, axis=axis).T)
        t = np.clip(a / lim, -1, 1)
        rgb = np.ones((*a.shape, 3), np.float32) * 255
        for mask, color in [(t < 0, [190, 42, 50]), (t > 0, [38, 85, 186])]:
            rgb[mask] = 255 + (np.abs(t[mask, None]) * (np.array(color) - 255))
        im = Image.fromarray(rgb.astype(np.uint8))
        factor = min(5, 420 / max(im.size))
        im = im.resize(
            (max(1, round(im.width * factor)), max(1, round(im.height * factor))),
            Image.Resampling.NEAREST,
        )
        images.append(im)
        labels.append(f"Grid {'XYZ'[axis]} = {origin[axis] + index * pitch:.3f}")
    return panel(
        images,
        labels,
        f"{aid} · SDF (red < 0 < blue; ±{lim:.3g} normalized units)",
        420,
    )


def mapped_image(folder, aid, mode):
    original = load_mask(folder, aid, True)
    with np.load(folder / f"{aid}-mapped-target.npz", allow_pickle=False) as data:
        mapped = data["mask"].astype(bool)
    if original.shape != mapped.shape:
        raise ValueError("Mask dimensions differ")
    rgb = rgb_for(folder, original.shape)
    if mode == "mapped-mask":
        return panel(
            [
                overlay(rgb, original, [236, 151, 41]),
                overlay(rgb, mapped, [28, 151, 221]),
            ],
            ["Original mask", "Mapped depth samples"],
            aid,
        )
    with np.load(folder / f"{aid}-correspondence.npz", allow_pickle=False) as d:
        p = d["target_uv"]
    with np.load(
        folder / f"{aid}-reference-correspondence.npz", allow_pickle=False
    ) as d:
        q = d["target_uv"]
    if p.shape != q.shape:
        raise ValueError("Correspondence dimensions differ")
    images = []
    for uv, c in [(p, "#e28c21"), (q, "#0098d4")]:
        im = Image.fromarray(rgb.copy())
        pen = ImageDraw.Draw(im)
        r = max(2, round(min(im.size) * 0.004))
        for x, y in uv[:: max(1, (len(uv) + 299) // 300)]:
            if (
                np.isfinite(x)
                and np.isfinite(y)
                and 0 <= x < im.width
                and 0 <= y < im.height
            ):
                pen.ellipse((x - r, y - r, x + r, y + r), fill=c, outline="white")
        images.append(im)
    return panel(images, ["Original target points", "Mapped target points"], aid)


def gate_image(folder, aid):
    e = next(r for r in read(folder, "sequential-debug.json", []) if r.get("id") == aid)
    g = e["final_bbox_gate"]
    with np.load(folder / f"{aid}-mapped-target.npz", allow_pickle=False) as d:
        shape = d["mask"].shape
    im = Image.fromarray(rgb_for(folder, shape))
    d = ImageDraw.Draw(im)
    width = max(2, round(min(im.size) * 0.005))
    for key, color in [("target", "#e39a29"), ("rendered", "#1ea1ed")]:
        x, y, r, b = g[key]
        d.rectangle((x, y, r - 1, b - 1), outline=color, width=width)
    return panel(
        [im],
        ["Orange: target; blue: final visible render"],
        f"{aid} · {g['reason']} · ratios {g['ratios'][0]:.2f}, {g['ratios'][1]:.2f}",
    )


def render(folder, item):
    mode = item["mode"]
    args = item["args"]
    if mode == "file":
        if not safe_file(folder, item["name"]):
            raise FileNotFoundError(item["name"])
        return (folder / item["name"]).read_bytes()
    if mode == "depth":
        return depth_preview(folder)
    if mode == "reference":
        return reference_preview(folder, *args)
    if mode == "contact":
        return contact_preview(folder, *args)
    if mode == "contact-regions":
        im = contact_regions(folder, *args)
    elif mode in ("normal", "valid"):
        with np.load(folder / "geometry.npz", allow_pickle=False) as z:
            p = z["points"]
            valid = z["mask"].astype(bool) & np.isfinite(p).all(-1) & (p[..., 2] > 0)
            normal = z["normal"] if mode == "normal" else None
        if mode == "valid":
            im = Image.fromarray(valid.astype(np.uint8) * 255)
        else:
            valid &= np.isfinite(normal).all(-1)
            a = np.full((*valid.shape, 3), 32, np.uint8)
            a[valid] = np.rint(np.clip((normal[valid] + 1) * 127.5, 0, 255)).astype(
                np.uint8
            )
            im = Image.fromarray(a)
    elif mode == "residual":
        with np.load(folder / "residual-debug.npz", allow_pickle=False) as z:
            a = z[args[0]]
        im = (
            Image.fromarray(a.astype(np.uint8) * 255) if a.dtype == bool else heatmap(a)
        )
    elif mode == "legend":
        im = Image.new("RGB", (600, 86), "white")
        im.paste(heatmap(np.tile(np.linspace(0, 1, 560), (26, 1))), (20, 12))
        d = ImageDraw.Draw(im)
        for x, label in [(20, "0"), (300, "0.5"), (580, "1")]:
            d.text((x, 44), label, anchor="mt", font=font(16), fill="#192b39")
    elif mode == "object":
        im = object_image(folder, *args)
    elif mode == "order":
        im = order_image(folder)
    elif mode == "sdf":
        im = sdf_image(folder, *args)
    elif mode in ("mapped-mask", "mapped-points"):
        im = mapped_image(folder, args[0], mode)
    elif mode == "gate":
        im = gate_image(folder, *args)
    elif mode == "final-mask":
        aid = args[0]
        rows = read(folder, "auto-objects.json", [])
        idx = next(i for i, r in enumerate(rows) if r["id"] == aid)
        with np.load(folder / "predicted_masks.npz", allow_pickle=False) as z:
            pred = z["masks"][idx].astype(bool)
        obs = load_mask(folder, aid, True)
        rgb = rgb_for(folder, obs.shape)
        if obs.shape != pred.shape:
            raise ValueError("Mask dimensions differ")
        im = panel(
            [overlay(rgb, obs, [236, 151, 41]), overlay(rgb, pred, [28, 151, 221])],
            ["Observed mask", "Final visible mask"],
            aid,
        )
    else:
        raise KeyError(mode)
    return png(im)


def archive(folder, items, group=None):
    out = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    total = 0
    manifest = {
        "files": [],
        "skipped": [],
        "note": "Only available 2D figures; 3D Watch screenshots are separate. No network inference.",
    }
    try:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for name, item in items.items():
                if group and item["group"] != group:
                    continue
                try:
                    if total >= LIMIT or (
                        item["mode"] == "file"
                        and (folder / name).stat().st_size
                        > min(FILE_LIMIT, LIMIT - total)
                    ):
                        raise ValueError("size_limit")
                    data = render(folder, item)
                    if len(data) > min(FILE_LIMIT, LIMIT - total):
                        raise ValueError("size_limit")
                    path = item["group"][:2] + "/" + name
                    z.writestr(path, data)
                    total += len(data)
                    manifest["files"].append(
                        {"file": path, "label": item["label"], "note": item["note"]}
                    )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    IndexError,
                    StopIteration,
                    TypeError,
                ) as e:
                    manifest["skipped"].append({"name": name, "reason": str(e)[:160]})
            z.writestr(
                "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2)
            )
        out.seek(0)
        return out
    except BaseException:
        out.close()
        raise
