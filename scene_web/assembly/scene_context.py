"""Scene observations, geometry and rendering for sequential assembly."""

import json
from pathlib import Path

import numpy as np
import torch

from scene_web.assembly.sdf_query import SDF, sdf_domain_corners
from scene_web.common.constants import (
    DEFAULT_COLLISION_WEIGHT,
    DEFAULT_CORRESPONDENCE_WEIGHT,
)
from scene_web.geometry.geometry_math import (
    as_float_tensor,
    intrinsics_to_gl_projection,
)
from scene_web.geometry.mesh_io import load_normalized_parts
from scene_web.geometry.plane_geometry import rectangle_frame
from scene_web.geometry.renderer import Renderer


class SceneContext:
    def __init__(self, spec):
        self.spec = spec
        self.folder = Path(spec["directory"])
        self.renderer = Renderer()
        meta = json.loads((self.folder / "geometry.json").read_text())
        with np.load(self.folder / "observations.npz") as obs:
            self.depth = obs["depth"]
            self.depth_valid = obs["valid"]
            self.k = obs["K"]
        with np.load(self.folder / "instances.npz") as instances:
            self.masks = instances["masks"]
        self.assets = meta["assets"]
        self.meshes = [load_normalized_parts(self.folder, a) for a in self.assets]
        self.size = tuple(meta["size"])
        self.near = meta["near"]
        self.far = meta["far"]
        self.proj = intrinsics_to_gl_projection(self.k, *self.size, self.near, self.far)
        # Only committed placements persist across insertion steps, on CPU.
        self.committed_depth = np.full(self.depth.shape, np.inf)
        self.committed_owner = np.full(self.depth.shape, -1, dtype=np.int32)
        self.reference_committed = set()
        self.committed_preview = None
        self.preview_rows = None
        self.structures = json.loads((self.folder / "auto-objects.json").read_text())
        self.contact_evidence = json.loads(
            (self.folder / "contact-evidence.json").read_text()
        )
        self.up = meta["gravity"]["up"]
        self.camera_to_world = np.asarray(
            json.loads((self.folder / "scene-frame.json").read_text())[
                "camera_to_world"
            ],
            dtype=np.float64,
        )
        R = self.camera_to_world[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(R), 1, atol=1e-5
        ):
            raise ValueError("Manhattan frame must be a proper rotation")
        # Geometry is uploaded lazily and retained for this scene's lifetime.
        self.local_geometry = {}
        self.committed_geometry = {}
        self.geometry_constants = {}

    def geometry_path(self, i):
        return self.folder / f"{self.assets[i]['id']}-geometry.npz"

    def placement_geometry(self, i, device):
        """Pose-independent solid geometry; upload once per asset and device."""
        key = (i, torch.device(device))
        if key not in self.local_geometry:
            with np.load(self.geometry_path(i)) as data:
                cache = {
                    k: data[k]
                    for k in (
                        "sdf",
                        "origin",
                        "sdf_axes",
                        "pitch",
                        "bounds",
                        "interior",
                        "volume",
                        "points",
                    )
                }
            domain = sdf_domain_corners(cache)
            # Bound the actual SDF domain and all points queried by the optimizer.
            bounds = np.concatenate((domain, cache["points"], cache["interior"]))
            self.local_geometry[key] = {
                "field": SDF(cache, device),
                "interior": as_float_tensor(cache["interior"], device),
                "volume": float(cache["volume"]),
                "surface": as_float_tensor(cache["points"], device),
                "fixed_bounds": bounds,
                "bound_points": as_float_tensor(bounds, device),
            }
        return self.local_geometry[key]

    @torch.no_grad()
    def fixed_geometry(self, i, pose, device):
        """Prepare an immutable neighbour once, after its pose is committed."""
        key = (i, torch.device(device))
        if key not in self.committed_geometry:
            row = {"index": i, "plane": self.assets[i].get("kind") == "plane"}
            if row["plane"]:
                struct = self.structures[i]
                origin, basis, lengths = rectangle_frame(struct["cloud"])
                row.update(
                    normal=as_float_tensor(struct["normal"], device),
                    centre=as_float_tensor(struct["centre"], device),
                    rectangle_origin=as_float_tensor(origin, device),
                    basis=as_float_tensor(basis, device),
                    lengths=as_float_tensor(lengths, device),
                    back_limit=struct.get("back_limit"),
                )
            else:
                local = self.placement_geometry(i, device)
                m = as_float_tensor(pose["matrix"], device)
                scale = pose["scale"]
                # Reduce in Manhattan/world axes, not in camera axes.
                bounds = local["fixed_bounds"]
                matrix = self.camera_to_world @ np.asarray(pose["matrix"])
                world = bounds @ matrix[:3, :3].T + matrix[:3, 3]
                # Tight mesh AABB for push direction, separate from the padded SDF broad phase.
                vertices = np.concatenate([part.vertices for part in self.meshes[i]])
                mesh_world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
                row.update(
                    mesh_box_min=as_float_tensor(mesh_world.min(0), device),
                    mesh_box_max=as_float_tensor(mesh_world.max(0), device),
                    surface_camera=local["surface"] @ m[:3, :3].T + m[:3, 3],
                    centre=m[:3, 3],
                    inv=torch.linalg.inv(m),
                    scale=scale,
                    field=local["field"],
                    box_min=as_float_tensor(world.min(0), device),
                    box_max=as_float_tensor(world.max(0), device),
                )
            self.committed_geometry[key] = row
        return self.committed_geometry[key]

    def placement_constants(self, device):
        key = torch.device(device)
        if key not in self.geometry_constants:
            self.geometry_constants[key] = (
                as_float_tensor(self.up, device),
                as_float_tensor(
                    [
                        self.spec["options"].get(
                            "collision_weight", DEFAULT_COLLISION_WEIGHT
                        ),
                        self.spec["options"].get(
                            "correspondence_weight", DEFAULT_CORRESPONDENCE_WEIGHT
                        ),
                    ],
                    device,
                ),
            )
        return self.geometry_constants[key]

    def render(self, i, matrix, *, color=True):
        return self.renderer.render(self.meshes[i], matrix, self.proj, self.size, color)

    def frozen_depth(self, state, moving):
        """Depth of committed objects, using a cumulative depth/owner map."""
        fixed = {j for j, on in enumerate(state["active"]) if on and j != moving}
        if not self.reference_committed <= fixed:
            raise AssertionError("Committed neighbours must remain fixed")
        for j in sorted(fixed - self.reference_committed):
            matrix = np.asarray(state["poses"][j]["matrix"])
            z = self.render(j, matrix, color=False)[2]
            hit = (
                np.isfinite(z)
                & (z > 0)
                & (
                    (z < self.committed_depth)
                    | ((z == self.committed_depth) & (j < self.committed_owner))
                )
            )
            self.committed_depth[hit] = z[hit]
            self.committed_owner[hit] = j
            self.reference_committed.add(j)
        return self.committed_depth

    def visibility(self, state):
        depths = {}
        zbuffer = np.full(self.depth.shape, np.inf)
        owner = np.full(self.depth.shape, -1, int)
        for i, active in enumerate(state["active"]):
            if not active:
                continue
            depth = self.render(
                i, np.asarray(state["poses"][i]["matrix"]), color=False
            )[2]
            depths[i] = depth
            hit = depth < zbuffer
            zbuffer[hit] = depth[hit]
            owner[hit] = i
        return depths, {i: owner == i for i in depths}
