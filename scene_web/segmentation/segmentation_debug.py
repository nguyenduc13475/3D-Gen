"""Segmentation diagnostics: masks, queries and structural plane fitting."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from scene_web.common.image_utils import resized_mask
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.segmentation.report_capture import ReportCapture


class SegmentationDebug:
    def __init__(self, folder, image):
        self.folder = folder
        self.image = image.convert("RGB")
        self.rows = []
        self.plane_audit = []
        self.contact_rows = []
        self.gravity_metadata = {}
        self.queries = []
        self.thumbs = []
        self.thumb_size = (128, 96)
        self.artifacts = not benchmark_enabled()
        self.report = ReportCapture(folder, self.image)

    def query(self, point, box, source):
        self.queries.append({"point": point, "box": box, "source": source})

    def plane_attempt(self, kind, instance, status, pixels):
        self.plane_audit.append(
            {
                "kind": kind,
                "instance_index": instance,
                "status": status,
                "pixels": pixels,
            }
        )

    def contact_attempt(
        self, a, b, score, accepted, tolerance, da, db, ca, cb, points_a, points_b
    ):
        self.contact_rows.append(
            {
                "a": a,
                "b": b,
                "score": score,
                "decision": "accepted" if accepted else "rejected",
                "tolerance": float(tolerance),
                "evidence_fraction": float((ca.mean() + cb.mean()) / 2),
                "evidence_count": int(ca.sum() + cb.sum()),
                "gap": float(np.median(np.r_[da, db])),
                "points_a": points_a.tolist(),
                "points_b": points_b.tolist(),
            }
        )

    def save_contacts(self, rows, masks, threshold):
        if not self.artifacts:
            return
        save_json(
            self.folder / "contact-evidence-debug.json",
            {
                "threshold": threshold,
                "candidates": self.contact_rows,
            },
        )
        by_id = {r["id"]: m for r, m in zip(rows, masks)}
        selected = self.contact_rows[:24]
        cw, ch = 420, 320
        sheet = Image.new(
            "RGB", (2 * cw, max(1, (len(selected) + 1) // 2) * ch), "#15212c"
        )
        draw = ImageDraw.Draw(sheet)
        if not selected:
            draw.text((15, 15), "No neighbouring valid mask samples", fill="white")
        for i, row in enumerate(selected):
            ma, mb = by_id[row["a"]], by_id[row["b"]]
            h, w = ma.shape
            rgb = np.asarray(self.image.resize((w, h))).copy()
            for mask, color in ((ma, [255, 210, 40]), (mb, [40, 150, 255])):
                rgb[mask] = (0.65 * rgb[mask] + 0.35 * np.array(color)).astype(np.uint8)
            panel = Image.fromarray(rgb)
            pen = ImageDraw.Draw(panel)
            color = "#4dff9a" if row["decision"] == "accepted" else "#ff7766"
            for x, y in row["points_a"] + row["points_b"]:
                pen.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            panel.thumbnail((cw - 12, ch - 86))
            ox, oy = i % 2 * cw, i // 2 * ch
            sheet.paste(panel, (ox + 6, oy + 82))
            draw.text((ox + 8, oy + 6), f"{row['a']} <-> {row['b']}", fill="white")
            draw.text(
                (ox + 8, oy + 22),
                f"{row['decision']}  score={row['score']:.4g}",
                fill=color,
            )
            draw.text(
                (ox + 8, oy + 38),
                f"gap={row['gap']:.4g}  tol={row['tolerance']:.4g}",
                fill="white",
            )
            draw.text(
                (ox + 8, oy + 54),
                f"matched samples={row['evidence_count']}",
                fill="white",
            )
        sheet.save(self.folder / "contact-evidence.png")

    def room_plane(self, kind, old_normal, normal, residuals):
        self.plane_audit.append(
            {
                "kind": kind,
                "status": "hard_manhattan_frame",
                "angle": float(
                    np.degrees(np.arccos(np.clip(normal @ old_normal, -1, 1)))
                ),
                "median_plane_residual": float(np.median(abs(residuals))),
            }
        )

    def gravity_evidence(self, source, score):
        self.gravity_metadata = {"source": source, "score": score}

    def save_structural_report(self, rows, bounds, gravity, world, semantic_queries):
        if not self.artifacts:
            return
        save_json(
            self.folder / "structural-debug.json",
            {
                "planes": [r for r in rows if r["kind"] == "plane"],
                "audit": self.plane_audit,
                "bounds": bounds,
                "gravity": {**gravity, **self.gravity_metadata},
                "camera_to_world": world.tolist(),
                "semantic_queries": semantic_queries,
                "note": "SAM3 supplies separate surface instances; MoGe points are used to fit each instance; unsupported surface pixels remain unresolved and are not sent to SAM3D.",
            },
        )

    def save_structures(self, structural):
        if not self.artifacts:
            return
        a = np.asarray(self.image).copy()
        a[structural] = (0.3 * a[structural] + 0.7 * np.array([30, 180, 255])).astype(
            np.uint8
        )
        Image.fromarray(a).save(self.folder / "debug-structures.png")

    def add(self, thumbnail, area, score, source, decision, point=None, metrics=None):
        idx = len(self.rows)
        self.rows.append(
            dict(
                id=idx,
                area=int(area),
                score=float(score),
                source=source,
                decision=decision,
                point=point,
                **(metrics or {}),
            )
        )
        self.thumbs.append(np.packbits(thumbnail) if self.artifacts else None)
        return idx

    def _save_queries(self):
        if not self.artifacts:
            return
        canvas = self.image.copy()
        draw = ImageDraw.Draw(canvas)
        for q in self.queries:
            color = "#ffbd55" if q["source"] == "ram_crop" else "#4dff9a"
            if q["box"] is not None:
                draw.rectangle(tuple(q["box"]), outline=color, width=2)
            if q["point"] is not None:
                x, y = q["point"]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        canvas.save(self.folder / "debug-queries.png")

    def _save_candidates(self, objects):
        if not self.artifacts:
            return
        selected = {
            r["candidate_id"]: r["id"] for r in objects if r["kind"] == "object"
        }
        for row in self.rows:
            row["object_id"] = selected.get(row["id"])
            if row["object_id"] is not None:
                row["decision"] = "selected"
            elif row["decision"] == "candidate":
                row["decision"] = "not_selected"
        cols = max(8, int(np.ceil(np.sqrt(len(self.rows)))))
        save_json(
            self.folder / "mask-debug.json",
            {
                "candidates": self.rows,
                "objects": objects,
                "queries": self.queries,
                "thumbnail_size": list(self.thumb_size),
                "sheet_columns": cols,
                "note": "Amber: RAM++ crop and search center; green: SAM3 point prompt. Candidate thumbnails show raw masks.",
            },
        )
        w, h = self.thumb_size
        cell_h = h + 32
        sheet = Image.new(
            "RGB",
            (cols * w, max(1, (len(self.rows) + cols - 1) // cols) * cell_h),
            "#14212c",
        )
        backdrop = np.asarray(self.image.resize((w, h)))
        draw = ImageDraw.Draw(sheet)
        for row, packed in zip(self.rows, self.thumbs):
            mask = np.unpackbits(packed, count=w * h).reshape(h, w).astype(bool)
            a = backdrop.copy()
            a[mask] = (0.35 * a[mask] + 0.65 * np.array([45, 220, 160])).astype(
                np.uint8
            )
            x = row["id"] % cols * w
            y = row["id"] // cols * cell_h
            sheet.paste(Image.fromarray(a), (x, y))
            draw.text(
                (x + 3, y + h),
                f"#{row['id']} {row['source']} {row['score']:.2f}",
                fill="white",
            )
            draw.text(
                (x + 3, y + h + 14), row["object_id"] or row["decision"], fill="#a9e5d1"
            )
        sheet.save(self.folder / "debug-candidates.jpg", quality=85)

    def _save_selected(self, objects, masks):
        if not self.artifacts:
            return
        w, h = self.image.size
        a = np.asarray(self.image).copy()
        rng = np.random.default_rng(42)
        labels = []
        scale = min(1.0, 384 / max(w, h))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        for row, mask in zip(objects, masks):
            mask = resized_mask(mask, (w, h))
            color = rng.integers(70, 255, 3)
            a[mask] = (0.45 * a[mask] + 0.55 * color).astype(np.uint8)
            small = resized_mask(mask, (sw, sh))
            if not mask.any():
                continue
            if small.any():
                dist = distance_transform_edt(np.pad(small, 1))[1:-1, 1:-1]
                y, x = np.unravel_index(dist.argmax(), small.shape)
                x, y = (
                    min(w - 1, int((x + 0.5) * w / sw)),
                    min(h - 1, int((y + 0.5) * h / sh)),
                )
                if not mask[y, x]:
                    y, x = np.unravel_index(mask.argmax(), mask.shape)
            else:
                y, x = np.unravel_index(mask.argmax(), mask.shape)
            labels.append((row["id"], int(x), int(y)))
        canvas = Image.fromarray(a)
        draw = ImageDraw.Draw(canvas)
        for name, x, y in labels:
            draw.text((x, y), name, fill="white", stroke_width=2, stroke_fill="black")
        canvas.save(self.folder / "debug-selected.png")

    def finish(self, objects, masks):
        if not self.artifacts:
            return
        self._save_queries()
        self._save_candidates(objects)
        self._save_selected(objects, masks)
