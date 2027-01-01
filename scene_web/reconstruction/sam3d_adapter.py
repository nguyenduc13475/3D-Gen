"""SAM3D mesh and pose adapter."""

import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scene_web.geometry.geometry_math import make_similarity_pose


def pointmap_p3d(points, valid):
    pointmap = points * np.array([-1, -1, 1], dtype=np.float32)
    pointmap[~valid] = np.nan
    return pointmap


def sam3d_pose(rotation_wxyz, translation, scale):
    q = np.asarray(rotation_wxyz, float).reshape(4)
    t = np.asarray(translation, float).reshape(3)
    s = np.asarray(scale, float).reshape(-1)

    if not np.all(s == s[0]):
        raise ValueError("SAM3D returned non-uniform scale")

    r = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()

    z_to_y = np.array(
        [
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0],
        ]
    )
    p3d_to_gl = np.diag([-1.0, 1.0, -1.0])

    return make_similarity_pose(
        p3d_to_gl @ t,
        p3d_to_gl @ r.T @ z_to_y,
        s[0],
    )


class Reconstructor:
    def __init__(self, spec, points, valid):
        import torch

        self.torch = torch

        root = Path(spec["root"])
        repo = root / "third_party/sam-3d-objects"
        config = root / "checkpoints/sam3d/checkpoints/pipeline.yaml"

        os.environ["CONDA_PREFIX"] = sys.prefix
        sys.path.insert(0, str(repo))

        module_spec = importlib.util.spec_from_file_location(
            "scene_sam3d_inference",
            repo / "notebook/inference.py",
        )
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)

        self.model = module.Inference(str(config), compile=False)

        self.pointmap = torch.from_numpy(pointmap_p3d(points, valid)).to("cuda")

    def __call__(self, image, mask, path, seed):
        rgba = self.model.merge_mask_to_rgba(image, mask)

        self.torch.cuda.synchronize()
        started = time.perf_counter()

        with self.torch.inference_mode():
            out = self.model._pipeline.run(
                rgba,
                None,
                seed=seed,
                pointmap=self.pointmap,
                stage1_only=False,
                with_mesh_postprocess=False,
                with_texture_baking=False,
                with_layout_postprocess=False,
                use_vertex_color=True,
                use_stage1_distillation=False,
                use_stage2_distillation=False,
                decode_formats=["mesh", "gaussian"],
            )

        self.torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - started

        def array(key):
            x = out[key]
            return (
                x.detach().float().cpu().numpy()
                if self.torch.is_tensor(x)
                else np.asarray(x)
            )

        pose = sam3d_pose(
            array("rotation"),
            array("translation"),
            array("scale"),
        )

        out["glb"].export(str(path))

        return {
            "reconstruction": "SAM3D",
            "initial_pose": pose,
            "inference_seconds": inference_seconds,
            "material": "SAM3D vertex appearance; may contain baked lighting",
        }
