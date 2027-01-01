"""Pass-one initialization, then frozen bottom-height order and sequential insertion."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scene_web.common.constants import DEFAULT_JOINT_BBOX_RATIO
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.geometry.geometry_math import transform_points
from scene_web.geometry.mesh_io import load_normalized_parts


def read(folder, name):
    return json.loads((folder / name).read_text())


def retain_assets(spec, ids):
    """Compact all identity-indexed inputs together, never regenerate a mesh.

    Immutable evidence and initialization records retain their original ID lists.
    Rejected GLBs and their caches remain on disk for debugging/asset export.
    """
    folder = Path(spec["directory"])
    meta = read(folder, "geometry.json")
    rows = read(folder, "auto-objects.json")
    assets = meta["assets"]
    old_ids = [a["id"] for a in assets]
    if old_ids != [r["id"] for r in rows] or old_ids != [
        a["id"] for a in spec["assets"]
    ]:
        raise ValueError("Asset / mask metadata identity mismatch")
    keep = [i for i, aid in enumerate(old_ids) if aid in ids]
    if not keep:
        raise ValueError("No accepted asset")
    if len(keep) == len(old_ids):
        return
    with np.load(folder / "auto-masks.npz") as data:
        masks, sky = data["masks"], data["sky"]
    with np.load(folder / "instances.npz") as data:
        render_masks = data["masks"]
    if len(masks) != len(old_ids) or len(render_masks) != len(old_ids):
        raise ValueError("Asset / mask count mismatch")
    masks = masks[keep]
    render_masks = render_masks[keep]
    manifest = read(folder, "generation.json")
    save_json(folder / "auto-objects.json", [rows[i] for i in keep])
    meta["assets"] = [assets[i] for i in keep]
    save_json(folder / "geometry.json", meta)
    spec["assets"] = [spec["assets"][i] for i in keep]
    save_json(folder / "request.json", spec)
    np.savez_compressed(
        folder / "auto-masks.npz",
        masks=masks,
        sky=sky,
        unresolved=~np.logical_or.reduce(masks) & ~sky,
    )
    save_json(folder / "generation.json", [row for row in manifest if row["id"] in ids])
    np.savez_compressed(folder / "instances.npz", masks=render_masks)


def bottom_height(vertices, pose, up):
    """Lowest point of the actual transformed mesh along normalized scene up."""
    up = np.asarray(up, float)
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Invalid scene up direction")
    xyz = transform_points(np.asarray(vertices), np.asarray(pose["matrix"]))
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Invalid mesh vertices for bottom-height sort")
    return float(np.min(xyz @ (up / norm)))


def initialize(spec, emit):
    folder = Path(spec["directory"])
    meta = read(folder, "geometry.json")
    assets = meta["assets"]
    up = meta["gravity"]["up"]
    matched = read(folder, "matched.json")
    second = read(folder, "second-matched.json")
    records = {}
    for asset in assets:
        if asset.get("kind") == "plane":
            continue
        aid = asset["id"]
        original = asset["normalized_pose"]
        first = matched.get(aid, {})
        pose = first.get("pose") or original
        vertices = np.concatenate(
            [m.vertices for m in load_normalized_parts(folder, asset)]
        )
        records[aid] = {
            "pose": pose,
            "sam3d_pose": original,
            "source": "mast3r_first" if first.get("pose") else "sam3d",
            "first_match": first,
            "second_match": second[aid],
            "bottom_height": bottom_height(vertices, pose, up),
        }
        emit(
            f"Initialize {aid}: {records[aid]['source']}; bottom={records[aid]['bottom_height']:.6g}"
        )
    order = sorted(records, key=lambda aid: (records[aid]["bottom_height"], aid))
    save_json(
        folder / "initialization.json",
        {
            "order": order,
            "up": up,
            "records": records,
            "index_ids": [a["id"] for a in assets],
            "policy": "ascending initial mesh bottom height",
        },
    )
    from scene_web.assembly.watch import enabled, first_stage

    if enabled():
        first_stage(spec, emit, {"records": records, "order": order})
    save_json(folder / "auto-poses.json", records)
    emit(f"Bottom-height order: {', '.join(order)}")


def gravity_permissions(assets, boxes):
    """Freeze the gravity gate from retained pass-one Manhattan AABBs."""
    has_floor = any(
        a.get("kind") == "plane" and a.get("semantic") in ("floor", "ground")
        for a in assets
    )
    bounds = {aid: np.asarray(b) for aid, b in boxes.items() if b is not None}
    return {
        aid: has_floor
        or (
            aid in bounds
            and any(
                other != aid
                and b[0, 1] < bounds[aid][0, 1]
                and np.all(
                    np.minimum(bounds[aid][1, [0, 2]], b[1, [0, 2]])
                    >= np.maximum(bounds[aid][0, [0, 2]], b[0, [0, 2]])
                )
                for other, b in bounds.items()
            )
        )
        for aid in boxes
    }


def assemble(spec, emit):
    from scene_web.assembly.scene_context import SceneContext
    from scene_web.assembly.sequential_insert import insert

    folder = Path(spec["directory"])
    ev = SceneContext(spec)
    plan = read(folder, "initialization.json")
    ids = [a["id"] for a in ev.assets]
    if plan["index_ids"] != ids:
        raise ValueError("Initialization identity mismatch")
    from scene_web.assembly.watch import begin, enabled, update

    if enabled():
        begin(ev, plan, emit)
    events = [
        {"id": a["id"], "kind": "plane", "accepted": True, "reason": "fixed_structure"}
        for a in ev.assets
        if a.get("kind") == "plane"
    ]
    save_json(folder / "sequential-debug.json", events)
    placed = {}
    save_json(folder / "placed-state.json", placed)
    state = {
        "active": [a.get("kind") == "plane" for a in ev.assets],
        "poses": [a["normalized_pose"] for a in ev.assets],
    }
    index = {aid: i for i, aid in enumerate(ids)}
    order, records = plan["order"], plan["records"]
    from scene_web.assembly.image_reference import reference_parents

    parents, boxes, diagnostics = reference_parents(ev, order, records)
    state.update(
        gravity_allowed=gravity_permissions(ev.assets, boxes),
        reference_parents=parents,
        reference_diagnostics=diagnostics,
        asset_index=index,
        reference_base={
            aid: records[aid]["second_match"]["pose"] or records[aid]["pose"]
            for aid in order
        },
    )
    reference_doc = {
        "parents": parents,
        "bounds_source": "mast3r_first_mesh",
        "pose_sources": {aid: records[aid]["source"] for aid in order},
        "bounds": boxes,
        "pairs": diagnostics,
        "applied": {},
    }
    benchmark = benchmark_enabled()
    if not benchmark:
        save_json(folder / "support-reference.json", reference_doc)
    for step, aid in enumerate(order, 1):
        start = perf_counter()
        emit(f"Insert {step}/{len(order)}: {aid}")
        record = records[aid]
        result = insert(ev, state, index[aid], record, placed, emit)
        reference_doc["applied"][aid] = result["reference_frame"]
        if not benchmark:
            save_json(folder / "support-reference.json", reference_doc)
        events.append(
            dict(
                result,
                bottom_height=record["bottom_height"],
                seconds=perf_counter() - start,
            )
        )
        save_json(folder / "sequential-debug.json", events)
    keep = {aid for aid, active in zip(ids, state["active"]) if active}
    if not benchmark:
        save_json(
            folder / "generation-selection.json",
            {
                "original_ids": ids,
                "accepted_ids": [aid for aid in ids if aid in keep],
                "checks": events,
                "thresholds": {
                    "bbox_ratio": spec["options"].get(
                        "joint_bbox_ratio", DEFAULT_JOINT_BBOX_RATIO
                    )
                },
                "insertion_order": order,
                "committed_order": [aid for aid in order if aid in placed],
                "note": "Final bbox gate after optimization; rejected GLBs retained.",
            },
        )
    if enabled():
        update(
            folder, status="complete", accepted_ids=[aid for aid in ids if aid in keep]
        )
    retain_assets(spec, keep)
