"""Single-start rigid clipped gradient descent from the reference-composed pose. Commit terminal iterate."""

import numpy as np
import torch

from scene_web.assembly.correspondence_loss import CorrespondenceLoss
from scene_web.assembly.placement_problem import PlacementProblem
from scene_web.common.constants import (
    COLLISION_MARGIN_WEIGHT,
    CORRESPONDENCE_DEPTH_WEIGHT,
    DEFAULT_AUTO_SCALE_LIMIT,
    DEFAULT_JOINT_CONTACT_GUIDANCE,
    DEFAULT_JOINT_GRAVITY_GUIDANCE,
    DEFAULT_JOINT_LR,
    DEFAULT_JOINT_PREVIEW_EVERY,
    DEFAULT_JOINT_STEPS,
)
from scene_web.geometry.geometry_math import (
    relative_parameters_to_pose,
)

GD_TRANSLATION_CAP = 0.01  # in units of reference radius
GD_ROTATION_CAP = np.deg2rad(1.0)  # rotation-vector radians


def gd_delta(gradient, lr):
    """Stateless descent, preserving direction within each parameter block."""
    delta = -lr * gradient.detach()
    blocks = []
    for block, cap in (
        (delta[:, :3], GD_TRANSLATION_CAP),
        (delta[:, 3:6], GD_ROTATION_CAP),
    ):
        norm = torch.linalg.vector_norm(block, dim=-1, keepdim=True)
        blocks.append(block * (cap / norm.clamp_min(1e-12)).clamp_max(1.0))
    return torch.cat(blocks, dim=-1)


def optimize(
    ev,
    state,
    i,
    on_step=None,
    emit=lambda message: None,
    *,
    device=None,
    watch=None,
    use_prior=False,
):
    opts = ev.spec["options"]
    device = torch.device(device or "cuda")
    aid = ev.assets[i]["id"]
    correspondence = (
        None
        if use_prior
        else CorrespondenceLoss(
            ev.folder / f"{aid}-reference-correspondence.npz",
            ev.k,
            device,
            state["poses"][i]["scale"],
        )
    )
    names = ("collision", "prior" if use_prior else "correspondence")
    problem = PlacementProblem(ev, state, i, device, correspondence)
    steps = DEFAULT_JOINT_STEPS
    every = max(1, int(opts.get("joint_preview_every", DEFAULT_JOINT_PREVIEW_EVERY)))
    lr = float(opts.get("joint_lr", DEFAULT_JOINT_LR))
    strength = float(opts.get("joint_contact_guidance", DEFAULT_JOINT_CONTACT_GUIDANCE))
    gravity_strength = float(
        opts.get("joint_gravity_guidance", DEFAULT_JOINT_GRAVITY_GUIDANCE)
    )
    gravity_allowed = state["gravity_allowed"][aid]
    if not gravity_allowed:
        gravity_strength = 0.0
        emit(f"{aid}: gravity disabled (no floor or projected support)")
    theta = torch.nn.Parameter(torch.zeros((1, 6), device=device))
    trace, warnings = [], []
    if not problem.interior.shape[-2]:
        warnings.append("empty_interior_collision_surface_only")
    completed = 0

    def evaluate():
        pose = relative_parameters_to_pose(
            theta,
            problem.base_translation,
            problem.base_rotation,
            problem.radius,
            scale_limit=DEFAULT_AUTO_SCALE_LIMIT,
        )
        total, terms, diag = problem.losses(pose, theta)
        return pose, total, terms, diag

    @torch.no_grad()
    def record(pose, total, terms, diag, step):
        return {
            "step": step,
            "total": float(total[0]),
            "terms": dict(zip(names, terms[0].cpu().tolist())),
            **{k: float(v[0]) for k, v in diag.items()},
            "pose": {k: v[0].cpu().tolist() for k, v in pose.items()},
        }

    if watch:
        watch.doc["optimizer"] = {
            "observation_mode": "pose_prior" if use_prior else "correspondence",
            "steps": steps,
            "method": "clipped_gradient_descent",
            "translation_step_cap_radius": GD_TRANSLATION_CAP,
            "rotation_vector_step_cap_rad": GD_ROTATION_CAP,
            "lr": lr,
            "radius": problem.radius,
            "weights": dict(zip(names, problem.weights.cpu().tolist())),
            "contact_strength": strength,
            "gravity_strength": gravity_strength,
            "gravity_gate": "pass_one_support_or_floor_and_zero_forward_loss_and_no_detected_bidirectional_violation",
            "gravity_allowed": gravity_allowed,
            "up": problem.up.cpu().tolist(),
            "contact_radius": problem.contact_radius,
            "parameter_space": "theta: translation / reference radius, rotation vector (radians); GL camera axes",
            "box_space": "manhattan_world",
            "fixed_boxes": {
                ev.assets[r["index"]]["id"]: [
                    r["box_min"].cpu().tolist(),
                    r["box_max"].cpu().tolist(),
                ]
                for r in problem.solids
            },
            "collision_model": "one-way clearance-band SDF (interior; surface fallback if empty)",
            "collision_gradient": "translation_and_rotation",
            "collision_margin": problem.collision_margin,
            "collision_margin_weight": COLLISION_MARGIN_WEIGHT,
            "correspondence_depth_weight": None
            if use_prior
            else CORRESPONDENCE_DEPTH_WEIGHT,
            "contact_weights": {
                ev.assets[j]["id"]: v for j, v in problem.contact_weights.items()
            },
        }
        watch.flush()
        problem.record_pairs = True

    def raw_gradient(value):
        if not value.requires_grad:
            return torch.zeros_like(theta)
        result = torch.autograd.grad(
            value.sum(), theta, retain_graph=True, allow_unused=True
        )[0]
        return result.detach() if result is not None else torch.zeros_like(theta)

    initial = None
    chosen = None
    for step in range(steps + 1):
        pose, total, terms, diag = evaluate()
        if not bool(
            torch.isfinite(total).all()
            & torch.isfinite(theta).all()
            & torch.isfinite(pose["matrix"]).all()
            & torch.isfinite(diag["contact_guidance_energy"]).all()
        ):
            warnings.append("nonfinite_gd_retained_reference_pose")
            if watch:
                watch.doc["failure"] = {"step": step, "reason": warnings[-1]}
                watch.flush()
            break
        if watch or step % every == 0 or step == steps:
            row = record(pose, total, terms, diag, step)
        if watch:
            with torch.no_grad():
                lo, hi = problem.moving_bounds(pose["matrix"][0])
                row["moving_box"] = [lo.cpu().tolist(), hi.cpu().tolist()]
                row["theta"] = theta[0].detach().cpu().tolist()
                row["pairs"] = {
                    ev.assets[j]["id"]: {
                        k: float(v.detach().reshape(-1)[0].cpu())
                        if isinstance(v, torch.Tensor)
                        else v
                        for k, v in r.items()
                    }
                    for j, r in problem.pair_debug.items()
                }
        if step % every == 0 or step == steps:
            if step == 0:
                initial = row
            trace.append(
                {
                    "step": step,
                    "total": row["total"],
                    "terms": row["terms"],
                    "scale": row["pose"]["scale"],
                }
            )
            emit(f"Placement GD {aid}: {step}/{steps}")
            if on_step:
                on_step(
                    state,
                    np.asarray(row["pose"]["matrix"]),
                    "joint_gd",
                    detail={
                        "total": row["total"],
                        "terms": row["terms"],
                        "step": step,
                        "total_steps": steps,
                        "lr": lr,
                    },
                )
        if step == steps:
            chosen = row
            if watch:
                watch.iteration(row, flush=True)
            break
        # Both translation and rotation receive collision gradients.
        collision_raw = raw_gradient(terms[:, 0])
        collision = collision_raw * problem.weights[0]
        push_raw, reverse_violation, reverse_checked = problem.desperate_push(pose)
        push = torch.zeros_like(theta)
        push[:, :3] = push_raw * problem.weights[0]
        energy = terms[:, 1] * problem.weights[1]
        if strength:
            energy = energy + strength * diag["contact_guidance_energy"]
        # Disable gravity whenever the unweighted clearance-band loss is nonzero.
        gravity = torch.zeros_like(theta)
        gravity[:, :3] = (
            (terms[:, 0].detach() == 0)[:, None]
            * (not reverse_violation)
            * gravity_strength
            * problem.up
        )
        if watch:
            raw = {
                names[0]: collision_raw,
                names[1]: raw_gradient(terms[:, 1]),
                "contact": raw_gradient(diag["contact_guidance_energy"]),
            }
            weighted = {
                names[0]: collision,
                names[1]: raw[names[1]] * problem.weights[1],
                "contact": raw["contact"] * strength,
            }
            weighted["gravity"] = gravity
            weighted["desperate_push"] = push
            row["reverse_checked"] = reverse_checked
            row["reverse_violation"] = reverse_violation
            row["raw_gradients"] = {k: v[0].cpu().tolist() for k, v in raw.items()}
            row["weighted_gradients"] = {
                k: v[0].cpu().tolist() for k, v in weighted.items()
            }
        gradient = torch.autograd.grad(energy.sum(), theta)[0] + collision
        gradient += gravity + push
        if watch:
            row["gradient"] = gradient[0].detach().cpu().tolist()
            row["gradient_sum_residual"] = float(
                (gradient - sum(weighted.values())).norm().detach().cpu()
            )
            theta_before = theta.detach().clone()
        if not bool(torch.isfinite(gradient).all()):
            warnings.append("nonfinite_gradient_retained_reference_pose")
            if watch:
                watch.doc["failure"] = {"step": step, "reason": warnings[-1]}
                watch.iteration(row, flush=True)
            break
        with torch.no_grad():
            theta.add_(gd_delta(gradient, lr))
        if watch:
            row["gd_delta"] = (theta.detach() - theta_before)[0].cpu().tolist()
            watch.iteration(row, flush=(step % every == 0))
        completed = step + 1
    out = dict(state, poses=list(state["poses"]))
    if chosen is not None:
        out["poses"][i] = chosen["pose"]
    else:
        # Numerical failure is not a competing candidate or intermediate checkpoint.
        chosen = initial
    penetration = chosen["max_penetration"] if chosen else None
    if penetration is not None and penetration > 0.01 * problem.radius:
        warnings.append("excessive_penetration")
    if watch:
        watch.doc["optimizer_outcome"] = {
            "steps_completed": completed,
            "warnings": warnings,
            "pose": out["poses"][i],
        }
        watch.flush()
    return out, {
        "stage": "joint_optimization",
        "optimizer": "clipped_gradient_descent",
        "translation_step_cap_radius": GD_TRANSLATION_CAP,
        "rotation_vector_step_cap_rad": GD_ROTATION_CAP,
        "chosen": chosen,
        "steps_completed": completed,
        "baseline_loss": initial["total"] if initial else None,
        "correspondence_source": None
        if use_prior
        else "reference_mapped_mast3r_second",
        "observation_mode": "pose_prior" if use_prior else "correspondence",
        "correspondence_space": None if use_prior else "pixel_2d_plus_axial_depth",
        "auto_scale_limit": DEFAULT_AUTO_SCALE_LIMIT,
        "gravity_gate": "pass_one_support_or_floor_and_zero_forward_loss_and_no_detected_bidirectional_violation",
        "gravity_allowed": gravity_allowed,
        "collision_gradient": "translation_and_rotation",
        "collision_margin": problem.collision_margin,
        "collision_margin_weight": COLLISION_MARGIN_WEIGHT,
        "correspondence_depth_weight": None
        if use_prior
        else CORRESPONDENCE_DEPTH_WEIGHT,
        "correspondence_count": 0 if use_prior else len(correspondence.x),
        "trace": trace,
        "geometry_relations": len(problem.contact_weights),
        "needs_review": bool(warnings),
        "warnings": warnings,
        "penetration": penetration,
    }
