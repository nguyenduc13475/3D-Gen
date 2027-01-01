"""Publish camera previews at optimizer checkpoints and stage boundaries."""

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scene_web.common.json_io import save_json
from scene_web.geometry.geometry_math import (
    intrinsics_to_gl_projection,
    resize_intrinsics,
)


class PlacementMonitor:
    def __init__(self, ev, index):
        self.ev, self.index = ev, index
        self.folder = Path(ev.folder)
        if ev.preview_rows is None:
            path = self.folder / "trace-index.json"
            ev.preview_rows = json.loads(path.read_text()) if path.exists() else []
        with Image.open(self.folder / "media.png") as source:
            sw, sh = source.size
        ratio = min(1.0, 960.0 / max(sw, sh))
        self.size = (max(1, round(sw * ratio)), max(1, round(sh * ratio)))
        k = resize_intrinsics(ev.k, ev.size, self.size)
        self.proj = intrinsics_to_gl_projection(k, *self.size, ev.near, ev.far)

    def _compose(self, active, matrices):
        """Keep the committed image/depth, render only the moving object per frame."""
        ev, i = self.ev, self.index
        fixed = {j for j, on in enumerate(active) if j != i and on}
        if ev.committed_preview is None:
            w, h = self.size
            ev.committed_preview = (
                np.full((h, w, 3), 245, np.uint8),
                np.full((h, w), np.inf),
                np.full((h, w), -1, int),
                set(),
            )
        image, depth, owner, committed = ev.committed_preview
        if not committed <= fixed:
            raise AssertionError("Committed preview neighbours must remain fixed")
        for j in sorted(fixed - committed):
            rgb, _, z = ev.renderer.render(
                ev.meshes[j], np.asarray(matrices[j]), self.proj, self.size
            )
            hit = (z < depth) | (np.isfinite(z) & (z == depth) & (j < owner))
            image[hit] = np.uint8(np.clip(rgb[hit], 0, 1) * 255)
            depth[hit] = z[hit]
            owner[hit] = j
            committed.add(j)
        if not active[i]:
            return image.copy()
        rgb, _, z = ev.renderer.render(
            ev.meshes[i], np.asarray(matrices[i]), self.proj, self.size
        )
        hit = (z < depth) | (np.isfinite(z) & (z == depth) & (i < owner))
        result = image.copy()
        result[hit] = np.uint8(np.clip(rgb[hit], 0, 1) * 255)
        return result

    def capture(self, state, matrix, phase, *, detail=None):
        m = np.asarray(matrix, float)
        if m.shape != (4, 4) or not np.isfinite(m).all():
            return
        active = state["active"]
        matrices = [p["matrix"] for p in state["poses"]]
        matrices[self.index] = m
        image = Image.fromarray(self._compose(active, matrices))
        rows_path = self.folder / "trace-index.json"
        rows = self.ev.preview_rows
        seq = len(rows) + 1
        image_name = f"trace-{seq:05d}.jpg"
        # Publish immutable image first, then the metadata that references it.
        temporary = self.folder / (image_name + ".tmp")
        image.save(temporary, "JPEG", quality=85)
        os.replace(temporary, self.folder / image_name)
        image.save(self.folder / "live-preview.next.png", "PNG")
        os.replace(
            self.folder / "live-preview.next.png", self.folder / "live-preview.png"
        )
        detail = dict(detail or {})
        asset_id = self.ev.assets[self.index]["id"]
        rows.append(
            {
                "frame": seq,
                "asset": asset_id,
                "phase": str(phase),
                "image": image_name,
                "matrix": m.tolist(),
                "detail": detail,
            }
        )
        save_json(self.folder / "trace-index.next.json", rows)
        os.replace(self.folder / "trace-index.next.json", rows_path)
        placed = sum(
            j
            and self.ev.assets[i].get("kind") != "plane"
            and (i != self.index or detail.get("accepted") is True)
            for i, j in enumerate(active)
        )
        save_json(
            self.folder / "live-preview.next.json",
            {
                "revision": str(time.time_ns()),
                "image": image_name,
                "frame": seq,
                "asset": asset_id,
                "phase": str(phase),
                "accepted": detail.get("accepted"),
                "placed": placed,
                "reason": detail.get("reason", str(phase)),
                "optimization": detail if phase == "joint_gd" else None,
            },
        )
        os.replace(
            self.folder / "live-preview.next.json", self.folder / "live-preview.json"
        )
