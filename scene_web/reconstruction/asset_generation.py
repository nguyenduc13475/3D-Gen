"""Generate every segmented asset once, before any pose refinement or insertion."""

import json
from pathlib import Path

import numpy as np

from scene_web.common.json_io import save_json
from scene_web.geometry.geometry_math import make_similarity_pose
from scene_web.observations import prepare_observations


def generate_plane_mesh(row, mask, rgb, path):
    import trimesh

    front = np.asarray(row["cloud"], float)
    n = np.asarray(row["normal"], float)
    thickness = max(np.linalg.norm(np.ptp(front, axis=0)) * 0.002, 1e-5)

    count = len(front)
    vertices = np.r_[front, front - n * thickness]

    faces = [[0, i, i + 1] for i in range(1, count - 1)]
    faces += [[count, count + i + 1, count + i] for i in range(1, count - 1)]

    for i in range(count):
        j = (i + 1) % count
        faces.extend([[i, count + i, count + j], [i, count + j, j]])

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    color = np.median(rgb[mask], axis=0) / 255.0
    color = np.where(
        color <= 0.04045,
        color / 12.92,
        ((color + 0.055) / 1.055) ** 2.4,
    )
    mesh.visual.vertex_colors = np.r_[np.rint(color * 255), 255].astype(np.uint8)

    mesh.export(path)

    return {"thickness": thickness}


def generate_assets(spec, emit):
    reconstruct = None
    folder = Path(spec["directory"])
    opts = spec["options"]
    rows = json.loads((folder / "auto-objects.json").read_text())
    with np.load(folder / "auto-masks.npz") as d:
        masks = d["masks"]
    image, points, valid, _ = prepare_observations(spec)
    full = np.asarray(image)
    assets = []
    manifest = []
    sam3d_layout = []

    for i, row in enumerate(rows):
        aid = row["id"]
        path = folder / f"{aid}.glb"
        emit(f"Generate {len(assets) + 1}/{len(rows)}: {aid}")
        if row["kind"] == "plane":
            extra = generate_plane_mesh(row, masks[i], full, path)
            extra["initial_pose"] = make_similarity_pose(np.zeros(3), np.eye(3), 1.0)
        else:
            mask = masks[i]
            if reconstruct is None:
                from scene_web.reconstruction.sam3d_adapter import Reconstructor

                reconstruct = Reconstructor(spec, points, valid)
            extra = reconstruct(full, mask, path, opts["seed"] + i)
            sam3d_layout.append({"id": aid, "initial_pose": extra["initial_pose"]})
            emit(f"SAM3D {aid}: {extra['inference_seconds']:.2f}s")
        assets.append(
            {
                "id": aid,
                "name": row["name"],
                "kind": row["kind"],
                "semantic": row.get("semantic"),
                "initial_pose": extra["initial_pose"],
            }
        )
        manifest.append(dict(row, **extra))
    if not assets:
        raise ValueError("No generated asset")
    spec["assets"] = assets
    spec.pop("current_asset", None)
    save_json(folder / "request.json", spec)
    save_json(folder / "generation.json", manifest)
    save_json(folder / "sam3d-layout.json", sam3d_layout)
