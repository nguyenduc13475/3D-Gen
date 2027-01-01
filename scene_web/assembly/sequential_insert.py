"""One insertion: compose local reference with cached pass-two pose, single GD, commit."""

import numpy as np

from scene_web.assembly.image_gates import bbox_gate, occlusion_depth
from scene_web.assembly.image_reference import (
    compose_pose,
    mapped_correspondence,
    mapped_mask,
    support_frame,
)
from scene_web.assembly.placement_optimizer import optimize
from scene_web.assembly.watch import Watch, enabled
from scene_web.common.constants import DEFAULT_JOINT_BBOX_RATIO
from scene_web.common.json_io import save_json
from scene_web.common.runtime_flags import benchmark_enabled
from scene_web.geometry.geometry_math import pose_for_original_mesh


def insert(ev, state, i, initialized, placed, emit):
    folder = ev.folder
    aid = ev.assets[i]["id"]
    state["active"][i] = True
    poses = state["poses"]
    poses[i] = initialized["pose"]
    fixed_ids = [
        a["id"] for j, a in enumerate(ev.assets) if state["active"][j] and j != i
    ]
    watch = Watch(ev, i, fixed_ids, initialized) if enabled() else None
    if watch:
        watch.stage("insert", poses[i])
    # Camera-only report frames at stage boundaries. No GPU buffers retained
    # across GD, and diagnostics are never used as optimization input.
    monitor = None
    benchmark = benchmark_enabled()
    if enabled() and not benchmark and not getattr(ev, "report_preview_failed", False):
        from scene_web.assembly.placement_timelapse import PlacementMonitor

        try:
            monitor = PlacementMonitor(ev, i)
        except Exception as exc:
            ev.report_preview_failed = True
            emit(f"Report preview unavailable: {type(exc).__name__}: {exc}")

    def capture(phase, *, current=True, detail=None):
        nonlocal monitor
        if monitor is None:
            return
        try:
            snapshot = state
            if not current:
                snapshot = dict(state, active=list(state["active"]))
                snapshot["active"][i] = False
            monitor.capture(snapshot, poses[i]["matrix"], phase, detail=detail)
        except Exception as exc:
            ev.report_preview_failed = True
            monitor = None
            emit(f"Report preview unavailable: {type(exc).__name__}: {exc}")

    capture("committed_context", current=False)
    capture("before_reference")

    fixed = ev.frozen_depth(state, i)
    second = initialized["second_match"]
    frame = support_frame(ev, state, i)
    if watch:
        watch.stage("mast3r_second", second["pose"] or poses[i], match=second)
    target = mapped_mask(ev, i, frame)
    if (frame["status"] != "identity" and not target.any()) or (
        second["pose"] is not None and not mapped_correspondence(ev, i, frame, target)
    ):
        frame = {
            "status": "identity",
            "reason": "invalid_mapped_target",
            "matrix": np.eye(4).tolist(),
            "candidate_parent": frame.get("candidate_parent"),
            "neighbours": [],
        }
        target = mapped_mask(ev, i, frame)
        if second["pose"] is not None:
            mapped_correspondence(ev, i, frame, target)
    frame["candidates"] = state.get("reference_diagnostics", {}).get(aid, [])
    if not benchmark:
        save_json(folder / f"{aid}-reference-frame.json", frame)
        np.savez_compressed(folder / f"{aid}-mapped-target.npz", mask=target)
        (folder / f"{aid}-watch-anchors.json").unlink(missing_ok=True)
    if second["pose"] is None:
        (folder / f"{aid}-reference-correspondence.npz").unlink(missing_ok=True)
    if watch:
        watch.reference(frame)
    emit(f"Reference {aid}: {frame['status']} ({frame['reason']})")
    stages = [{"stage": "mast3r_second", **second}]
    warnings = []
    if second["pose"] is not None:
        poses[i] = compose_pose(frame, second["pose"])
        stages.append({"stage": "reference_alignment", "pose": poses[i]})
        if watch:
            watch.stage("reference_alignment", poses[i])
    else:
        poses[i] = compose_pose(frame, poses[i])
        stages.append({"stage": "reference_alignment", "pose": poses[i]})
        if watch:
            watch.stage("reference_alignment", poses[i])
        # A rejected match must never disable physical optimization.
        warnings.append("mast3r_second_failed_using_pose_prior")
        emit(f"{aid}: no second inliers; optimize from retained pose with prior")
    capture("optimizer_initial")
    trial, audit = optimize(
        ev,
        state,
        i,
        watch=watch,
        emit=emit,
        use_prior=second["pose"] is None,
    )
    stages.append(audit)
    warnings.extend(audit["warnings"])
    final = trial["poses"][i]
    matrix = np.asarray(final["matrix"], dtype=float)
    # Reject meshes crossing the camera plane, even if most vertices are in front.
    # OpenGL camera coordinates look along -Z.
    if any(
        np.any(np.asarray(part.vertices) @ matrix[2, :3] + matrix[2, 3] >= -1e-6)
        for part in ev.meshes[i]
    ):
        gate = {"ok": False, "verified": True, "reason": "mesh_crosses_camera_plane"}
    else:
        z = ev.render(i, np.asarray(final["matrix"]), color=False)[2]
        occluder = occlusion_depth(ev, state, i, fixed)
        predicted = np.isfinite(z) & (z > 0) & (z < occluder)
        gate = bbox_gate(
            target,
            predicted,
            ev.spec["options"].get("joint_bbox_ratio", DEFAULT_JOINT_BBOX_RATIO),
        )
    accepted = bool(gate["ok"])
    if not gate["verified"]:
        warnings.append("final_bbox_unobservable")
    if accepted:
        placed[aid] = pose_for_original_mesh(
            final,
            ev.assets[i]["normalization_centre"],
            ev.assets[i]["normalization_radius"],
        )
        save_json(folder / "placed-state.json", placed)
    else:
        emit(f"Excluded {aid}: {gate['reason']}; original GLB retained")
    result = {
        "id": aid,
        "kind": "object",
        "accepted": accepted,
        "reason": ("committed_with_warning" if warnings else "committed")
        if accepted
        else gate["reason"],
        "final_bbox_gate": gate,
        "index_ids": [a["id"] for a in ev.assets],
        "fixed_ids": fixed_ids,
        "sam3d_initial_pose": initialized["sam3d_pose"],
        "initial_pose": initialized["pose"],
        "reference_frame": frame,
        "final_pose": final,
        "stages": stages,
        "chosen_source": "reference_alignment"
        if second["pose"]
        else initialized["source"],
        "chosen": audit.get("chosen"),
        "penetration": audit.get("penetration"),
        "contact_constrained": bool(audit.get("geometry_relations", 0)),
        "needs_review": bool(warnings),
        "warnings": warnings,
    }
    if not benchmark:
        save_json(folder / "insertion-result.json", result)
    state["poses"][i] = final
    state["active"][i] = accepted
    capture("acceptance", detail={"accepted": accepted, "reason": result["reason"]})
    if watch:
        watch.finish(result)
    return result
