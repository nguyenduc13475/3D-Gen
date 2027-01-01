"""Two losses and independent contact guidance against immutable neighbours."""

import torch
import torch.nn.functional as F

from scene_web.common.constants import (
    COLLISION_MARGIN_RATIO,
    COLLISION_MARGIN_WEIGHT,
    DEFAULT_JOINT_CONTACT_RADIUS,
)
from scene_web.geometry.geometry_math import (
    as_float_tensor,
    transform_points_tensor,
)


def projected_push_axis(a_min, a_max, b_min, b_max):
    """Largest fraction of moving projected AABB covered by fixed AABB.

    Manhattan coordinates are Y-up internally: prefer Y, X, Z on ties
    (Z, X, Y in a Z-up naming convention). Choose the nearer fixed face.
    """
    overlap = (torch.minimum(a_max, b_max) - torch.maximum(a_min, b_min)).clamp_min(0)
    extent = a_max - a_min
    # Compute normalized lengths first to avoid underflow in area products.
    fraction = torch.where(
        extent > 0, overlap / torch.where(extent > 0, extent, 1.0), 0.0
    )
    x, y, z = fraction.clamp(0, 1).unbind()
    ratios = torch.stack((y * z, x * z, x * y))
    # Treat only floating-point-scale differences as ties, not distinct scores.
    tied = torch.isclose(ratios, ratios.max(), rtol=1e-6, atol=1e-8)
    k = next(axis for axis in (1, 0, 2) if bool(tied[axis]))
    centre = (a_min + a_max) * 0.5
    positive = (centre - b_min).abs() >= (centre - b_max).abs()
    sign = 1.0 if bool(positive[k]) else -1.0
    return k, sign


class PlacementProblem:
    def __init__(self, ev, state, i, device, correspondence=None):
        opts = ev.spec["options"]
        base_pose = state["poses"][i]
        self.base_translation = as_float_tensor(base_pose["translation"], device)
        self.base_rotation = as_float_tensor(base_pose["rotation"], device)
        self.radius = base_pose["scale"]
        self.collision_margin = COLLISION_MARGIN_RATIO * self.radius
        local = ev.placement_geometry(i, device)
        self.field = local["field"]
        self.interior = local["interior"]
        self.surface = local["surface"]
        self.bound_points = local["bound_points"]
        # Only upload tight mesh vertices if a reverse violation actually occurs.
        self.mesh_parts = ev.meshes[i]
        self.push_vertices = None
        self.camera_to_world = as_float_tensor(ev.camera_to_world, device)
        self.up, self.weights = ev.placement_constants(device)
        self.neighbours = [
            ev.fixed_geometry(j, state["poses"][j], device)
            for j, on in enumerate(state["active"])
            if on and j != i
        ]
        self.contact_weights = self._contact_weights(ev, i)

        self.contact_radius = self.radius * float(
            opts.get("joint_contact_radius", DEFAULT_JOINT_CONTACT_RADIUS)
        )
        self.correspondence = correspondence
        self.record_pairs = False
        self.solids = [row for row in self.neighbours if not row["plane"]]
        if self.solids:
            self.fixed_min = torch.stack([row["box_min"] for row in self.solids])
            self.fixed_max = torch.stack([row["box_max"] for row in self.solids])
            self.has_evidence = torch.tensor(
                [row["index"] in self.contact_weights for row in self.solids],
                device=device,
                dtype=torch.bool,
            )

    def distance(self, row, world):
        if row["plane"]:
            d = (world - row["centre"]) @ row["normal"]
            xy = (world - row["rectangle_origin"]) @ row["basis"]
            excess = torch.maximum(-xy, xy - row["lengths"])
            outside = excess.amax(-1)
            lateral_sq = excess.clamp_min(0).square().sum(-1)
            distance = torch.where(
                outside > 0, torch.sqrt(lateral_sq + d.square() + 1e-12), d
            )
            # A rear cutoff is an influence gate, not a second physical face.
            # Beyond it the plane supplies neither collision nor contact guidance.
            back_limit = row.get("back_limit")
            if back_limit is not None:
                distance = torch.where(d >= -back_limit, distance, float("inf"))
            return distance
        local = transform_points_tensor(world, row["inv"])
        return row["field"](local) * row["scale"]

    def _contact_weights(self, ev, i):
        current = ev.assets[i]["id"]
        neighbours = {
            ev.assets[row["index"]]["id"]: row["index"] for row in self.neighbours
        }
        weights = {}
        for e in ev.contact_evidence:
            a, b = e["a"], e["b"]
            if current in (a, b):
                other = b if a == current else a
                if other in neighbours:
                    weights[neighbours[other]] = e["score"]
        return weights

    def contact_guidance(self, distances, weight):
        """Attract surface samples with positive gaps inside the capture radius."""
        with torch.no_grad():
            active = (distances > 0) & (distances < self.contact_radius)
            count = active.sum(-1).to(distances.dtype)
            max_gap = torch.where(active, distances, 0.0).amax(-1)
        x = torch.where(active, distances / self.contact_radius, 0.0)
        energy = 0.5 * weight * x.square().mean(-1)
        return energy, count, max_gap

    @torch.no_grad()
    def moving_bounds(self, m):
        points = transform_points_tensor(self.bound_points, self.camera_to_world @ m)
        return points.amin(-2), points.amax(-2)

    @torch.no_grad()
    def broad_phase(self, m, *, contact=True):
        if not self.solids:
            return {}
        lo, hi = self.moving_bounds(m)
        delta = torch.maximum(lo - self.fixed_max, self.fixed_min - hi).clamp_min(0)
        distance_sq = delta.square().sum(-1)
        overlap = (
            distance_sq == 0 if not contact else distance_sq < self.collision_margin**2
        )
        near = (distance_sq < self.contact_radius**2) & self.has_evidence
        if not contact:
            near = torch.zeros_like(near)
        flags = torch.stack((overlap, near), dim=-1).cpu().tolist()
        return {row["index"]: pair for row, pair in zip(self.solids, flags)}

    def geometry_terms(self, pose, *, penetration_only=False):
        # Keep the singleton batch dimension expected by GD and export.
        m = pose["matrix"]
        if m.shape != (1, 4, 4):
            raise ValueError("PlacementProblem expects exactly one pose")
        zero = m[:, 0, 0] * 0
        surface = transform_points_tensor(self.surface, m)
        interior = transform_points_tensor(self.interior, m)
        col = max_pen = contact_energy = guided_points = max_gap = zero
        active = self.broad_phase(m[0], contact=not penetration_only)

        self.forward_pairs = {}
        self.forward_surface_distances = {}
        if self.record_pairs:
            self.pair_debug = {}
        for row in self.neighbours:
            index = row["index"]
            rel = self.contact_weights.get(index)
            if row["plane"]:
                collision, contact = True, rel is not None and not penetration_only
            else:
                collision, contact = active[index]
            if self.record_pairs:
                self.pair_debug[index] = {
                    "broad_phase": collision,
                    "collision": False,
                    "contact": contact,
                    "analytic_plane": row["plane"],
                }
            if not collision and not contact:
                continue

            ds = self.distance(row, surface)
            if contact:
                energy, count, gap = self.contact_guidance(ds, rel)
                contact_energy = contact_energy + energy
                guided_points = guided_points + count
                max_gap = torch.maximum(max_gap, gap)
                if self.record_pairs:
                    self.pair_debug[index].update(
                        contact_energy=energy.detach(),
                        guided_points=count.detach(),
                        max_gap=gap.detach(),
                    )
            if not collision:
                continue

            # Interior samples within the positive clearance band also repel.
            dv = self.distance(row, interior) if interior.shape[-2] else None
            with torch.no_grad():
                penetration = F.relu(-ds).amax(-1)
                if dv is not None:
                    penetration = torch.maximum(penetration, F.relu(-dv).amax(-1))
                gate = penetration > 0
                max_pen = torch.maximum(max_pen, penetration)
            if penetration_only:
                continue

            distances = dv if dv is not None else ds
            negative = F.relu(-distances)
            band = F.relu(self.collision_margin - distances) - negative
            pair = (negative + COLLISION_MARGIN_WEIGHT * band).mean(-1) / self.radius
            col = col + pair
            if not row["plane"]:
                self.forward_pairs[index] = pair
                self.forward_surface_distances[index] = ds.detach()
            if self.record_pairs:
                self.pair_debug[index].update(
                    collision=bool(gate.item()),
                    penetration=penetration,
                    collision_loss=pair.detach(),
                )

        return col, {
            "max_penetration": max_pen,
            "contact_guidance_energy": contact_energy,
            "guided_contact_points": guided_points,
            "max_guided_gap": max_gap,
        }

    def desperate_push(self, pose):
        """Conditional bidirectional surface queries; return a camera-space pseudo-gradient.

        Choose the strongest violating pair so the guidance itself has one axis.
        The forward loss and its gradient remain unchanged.
        """
        translation = pose["translation"]
        push = torch.zeros_like(translation)
        best = 0.0
        violation = False
        checked = 0
        tolerance = 0.01 * self.radius
        weak_loss = 1e-2
        moving_box = None
        for row in self.solids:
            pair = self.forward_pairs.get(row["index"])
            if pair is None:
                continue  # already outside the forward clearance broad phase
            weak = bool((pair.detach() < weak_loss).item())
            inward = False
            if pair.requires_grad:
                g = torch.autograd.grad(
                    pair.sum(), translation, retain_graph=True, allow_unused=True
                )[0]
                if g is not None:
                    inward = bool(
                        (
                            (g.detach() * (translation.detach() - row["centre"])).sum()
                            > 0
                        ).item()
                    )
            if not (weak or inward):
                continue
            with torch.no_grad():
                m = pose["matrix"][0].detach()
                if moving_box is None:
                    if self.push_vertices is None:
                        self.push_vertices = torch.cat(
                            [
                                as_float_tensor(part.vertices, m.device)
                                for part in self.mesh_parts
                            ]
                        )
                    world = transform_points_tensor(
                        self.push_vertices, self.camera_to_world @ m
                    )
                    moving_box = (world.amin(0), world.amax(0))
                # An inward descent direction can be correct inside a cavity.
                # Use tight mesh AABBs, not the padded collision bounds.
                if inward and bool(
                    (
                        (moving_box[0] >= row["mesh_box_min"])
                        & (moving_box[1] <= row["mesh_box_max"])
                    ).all()
                ):
                    continue
                checked += 1
                points = row["surface_camera"]
                # Both directions use metric distances and the same tolerance.
                # Reuse the forward surface query already evaluated by geometry_terms.
                forward = self.forward_surface_distances[row["index"]].reshape(-1)
                reverse = forward.new_empty(0)
                if len(points):
                    local = transform_points_tensor(points, torch.linalg.inv(m))
                    reverse = (self.field(local) * pose["scale"][0].detach()).reshape(
                        -1
                    )
                d = torch.cat((forward, reverse))
                bad = d < tolerance
                if not bool(bad.any()):
                    continue
                violation = True
                axes = self.camera_to_world[:3, :3]
                k, sign = projected_push_axis(
                    *moving_box, row["mesh_box_min"], row["mesh_box_max"]
                )
                magnitude = float((tolerance - d[bad].min()) / self.radius)
                if magnitude > best:
                    best = magnitude
                    push[0] = -magnitude * sign * axes[k]
        return push, violation, checked

    @torch.no_grad()
    def max_penetration(self, pose):
        return self.geometry_terms(pose, penetration_only=True)[1]["max_penetration"]

    def losses(self, pose, theta=None):
        # Same forward pose, but physical terms treat current scale as constant.
        scale = pose["scale"].detach()
        linear = scale[:, None, None] * pose["rotation"]
        matrix = torch.cat(
            [
                torch.cat([linear, pose["translation"][..., None]], -1),
                pose["matrix"][:, 3:4, :],
            ],
            -2,
        )
        geometry_pose = dict(pose, matrix=matrix, scale=scale)
        col, diagnostics = self.geometry_terms(geometry_pose)
        if self.correspondence is None:
            if theta is None:
                raise ValueError("Pose prior requires relative parameters")
            # Dimensionless translation, rotation vector in radians, relative scale.
            observation = (
                theta.square().sum(-1) + (pose["scale"] / self.radius - 1).square()
            )
        else:
            observation = self.correspondence(pose["matrix"])
        terms = torch.stack([col, observation], -1)
        return (terms * self.weights).sum(-1), terms, diagnostics
