"""Read-only CPU visualizations of cached observations (no inference)."""

import io
import json

import numpy as np
from PIL import Image, ImageDraw


def png(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def depth_preview(folder):
    with np.load(folder / "geometry.npz", allow_pickle=False) as data:
        depth = np.asarray(data["points"][..., 2])
        valid = np.asarray(data["mask"], dtype=bool) & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return png(Image.new("RGB", (depth.shape[1], depth.shape[0]), "#202020"))
    lo, hi = np.percentile(depth[valid], [2, 98])
    t = np.clip((depth[valid] - lo) / max(hi - lo, 1e-8), 0, 1)
    # Near yellow, far purple; invalid dark grey. Percentile clipping is visual only.
    colors = np.array(
        [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84]]
    )
    rgb = np.full((*depth.shape, 3), 32, dtype=np.uint8)
    rgb[valid] = np.stack(
        [np.interp(t, np.linspace(0, 1, len(colors)), colors[:, c]) for c in range(3)],
        axis=1,
    ).astype(np.uint8)
    return png(Image.fromarray(rgb))


def contact_preview(folder, index):
    doc = json.loads((folder / "contact-evidence-debug.json").read_text())
    if not 0 <= index < len(doc["candidates"]):
        raise KeyError("Contact pair unavailable")
    row = doc["candidates"][index]
    source = folder / "before-assembly"
    if not (source / "auto-masks.npz").is_file():
        source = folder
    rows = json.loads((source / "auto-objects.json").read_text())
    with np.load(source / "auto-masks.npz", allow_pickle=False) as data:
        masks = data["masks"].astype(bool)
    by_id = {r["id"]: m for r, m in zip(rows, masks)}
    ma, mb = by_id[row["a"]], by_id[row["b"]]
    h, w = ma.shape
    with Image.open(folder / "media.png") as im:
        rgb = np.array(im.convert("RGB").resize((w, h)))
    base = (rgb.astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)
    for mask, color in ((ma, [240, 160, 35]), (mb, [30, 145, 230])):
        base[mask] = (0.45 * rgb[mask] + 0.55 * np.array(color)).astype(np.uint8)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    radius = max(2, round(min(w, h) * 0.003))
    a, b = row["points_a"], row["points_b"]
    # These are actual accepted distance-test samples, not inferred support edges.
    stride = max(1, (len(a) + 149) // 150)
    for p, q in zip(a[::stride], b[::stride]):
        draw.line([tuple(p), tuple(q)], fill="#10754b", width=max(1, radius // 2))
    for points in (a[::stride], b[::stride]):
        for x, y in points:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill="#21df83",
                outline="#075637",
            )
    return png(image)


def reference_preview(folder, index):
    """Draw the actual selected parent and Manhattan AABBs, Y up."""
    doc = json.loads((folder / "support-reference.json").read_text())
    ids = list(doc["parents"])
    if not 0 <= index < len(ids):
        raise KeyError("Reference object unavailable")
    child = ids[index]
    parent = doc["parents"][child]
    applied = doc.get("applied", {}).get(child, {})
    if applied.get("neighbours"):
        parent = applied["neighbours"][0]
    pair = next(
        (r for r in doc.get("pairs", {}).get(child, []) if r["parent"] == parent), {}
    )
    base = np.asarray(pair["base_bounds"], float) if "base_bounds" in pair else None
    boxes = {
        k: np.asarray(doc["bounds"][k], float)
        for k in (parent, child)
        if k is not None and doc["bounds"].get(k) is not None
    }
    image = Image.new("RGB", (960, 520), "white")
    draw = ImageDraw.Draw(image)
    from PIL import ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        title = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = title = ImageFont.load_default()
    draw.text(
        (24, 15),
        f"{parent or 'Camera (identity)'}  ->  {child}",
        fill="#172536",
        font=title,
    )
    frame_path = folder / f"{child}-reference-frame.json"
    frame = json.loads(frame_path.read_text()) if frame_path.is_file() else {}
    draw.text(
        (24, 49),
        f"Applied: {frame.get('status', 'pending')} / {frame.get('reason', 'not recorded yet')}"
        + (
            " | Pass-1 mesh bounds"
            if doc.get("bounds_source") == "mast3r_first_mesh"
            else " | Observed depth bounds"
        ),
        fill="#526174",
        font=font,
    )
    if not boxes:
        draw.text((24, 120), "No valid bounds", fill="#526174", font=font)
        return png(image)
    colors = {parent: "#d88a32", child: "#267abd"}
    for panel, (u, v, label) in enumerate(
        ((0, 2, "Top view (X-Z)"), (0, 1, "Side view (X-Y)"))
    ):
        x0 = panel * 480
        draw.text((x0 + 24, 88), label, fill="#172536", font=font)
        bounds = [b[:, [u, v]] for b in boxes.values()]
        extra = None
        if parent in boxes:
            a = boxes[parent]
            lo, hi = a[0, [u, v]].copy(), a[1, [u, v]].copy()
            margin = (0.15 if "pairs" in doc else 0.1) * (hi - lo)
            lo[0] -= margin[0]
            hi[0] += margin[0]
            if v == 2:
                lo[1] -= margin[1]
                hi[1] += margin[1]
            else:
                h = a[1, 1] - a[0, 1]
                lo[1] = a[0, 1] + 0.5 * h
                hi[1] = a[0, 1] + 1.5 * h
            extra = np.stack((lo, hi))
            bounds.append(extra)
        if base is not None:
            bounds.append(base[:, [u, v]])
        allp = np.concatenate(bounds)
        lo, hi = allp.min(0), allp.max(0)
        mid = (lo + hi) / 2
        scale = min(390 / max(hi[0] - lo[0], 1e-6), 290 / max(hi[1] - lo[1], 1e-6))

        def xy(p):
            q = (p - mid) * scale
            return (x0 + 240 + q[0], 285 - q[1])

        def rect(b):
            a, c = xy(b[0]), xy(b[1])
            return (a[0], c[1], c[0], a[1])

        if extra is not None:
            draw.rectangle(rect(extra), fill="#fff2d9", outline="#c6a56b", width=2)
        for aid, b in boxes.items():
            draw.rectangle(rect(b[:, [u, v]]), outline=colors[aid], width=4)
            if v == 1 and aid == child:
                a, c = xy(b[0, [u, v]]), xy(b[1, [u, v]])
                draw.line((a[0], a[1], c[0], a[1]), fill=colors[aid], width=7)
        if base is not None:
            draw.rectangle(rect(base[:, [u, v]]), outline="#15966a", width=3)
        draw.text(
            (x0 + 24, 450),
            "Expanded footprint; green = child base"
            if v == 2 and base is not None
            else "Expanded footprint"
            if v == 2
            else "Allowed child bottom: 0.5–1.5 H",
            fill="#876329",
            font=font,
        )
    draw.rectangle((24, 490, 40, 506), fill="#d88a32")
    draw.text((48, 486), "Selected parent", font=font, fill="#172536")
    draw.rectangle((260, 490, 276, 506), fill="#267abd")
    draw.text((284, 486), "Current object", font=font, fill="#172536")
    return png(image)
