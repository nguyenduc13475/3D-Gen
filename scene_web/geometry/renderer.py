"""Shared CUDA renderer for image matching, previews and evaluation."""

import numpy as np
from PIL import Image


class Renderer:
    """Shared rasterizer; callers own the lifetime of prepared GPU geometry."""

    def __init__(self):

        import nvdiffrast.torch as dr
        import torch

        self.torch, self.dr = torch, dr
        self.context = dr.RasterizeCudaContext()
        self.texture_limit = 2048

    def tensor(self, value, integer=False):
        return self.torch.as_tensor(
            np.ascontiguousarray(value),
            device="cuda",
            dtype=self.torch.int32 if integer else self.torch.float32,
        )

    def prepare(self, mesh):
        """Upload one mesh; the returned tensors are owned by the caller."""
        material = getattr(mesh.visual, "material", None)
        vertices = np.asarray(mesh.vertices)
        data = {
            "vertices": self.tensor(vertices),
            "faces": self.tensor(mesh.faces, True),
            "homogeneous": self.tensor(np.c_[vertices, np.ones(len(vertices))]),
            "uv": None,
            "texture": None,
            "colors": None,
            "factor": self.tensor([1, 1, 1, 1]),
            "cutoff": None,
        }
        factor = getattr(material, "baseColorFactor", None)
        if factor is not None:
            factor = np.asarray(factor, float)
            if factor.max() > 1:
                factor = factor / 255
            data["factor"] = self.tensor(factor)
        uv = getattr(mesh.visual, "uv", None)
        texture = getattr(material, "baseColorTexture", None)
        if texture is None:
            texture = getattr(material, "image", None)
        if texture is not None and uv is not None:
            texture = texture.convert("RGBA")
            texture.thumbnail(
                (self.texture_limit, self.texture_limit), Image.Resampling.LANCZOS
            )
            data["uv"] = self.tensor(uv)
            data["texture"] = self.tensor(
                np.asarray(texture, np.float32)[::-1].copy() / 255
            )[None]
        elif getattr(mesh.visual, "kind", None) == "vertex":
            data["colors"] = self.tensor(
                np.asarray(mesh.visual.vertex_colors, np.float32) / 255
            )
        if getattr(material, "alphaMode", None) == "MASK":
            cutoff = getattr(material, "alphaCutoff", None)
            data["cutoff"] = 0.5 if cutoff is None else float(cutoff)
        return data

    def rasterize(self, camera, faces, projection, size, local=None):
        """Batched camera-space homogeneous vertices; native bottom-up buffers.

        Depth is positive axial distance; background depth is zero here.
        Optional local coordinates share the same interpolation as depth.
        """
        torch, dr = self.torch, self.dr
        w, h = size
        clip = (camera @ projection.T).contiguous()
        rast, _ = dr.rasterize(self.context, clip, faces, resolution=[h, w])
        attributes = -camera[..., 2:3]
        if local is not None:
            attributes = torch.cat(
                (local.expand(*camera.shape[:-1], 3), attributes), dim=-1
            )
        values, _ = dr.interpolate(attributes.contiguous(), rast, faces)
        hit = rast[..., 3:4] > 0
        return rast, values, hit

    def render(self, meshes, matrix, p, size, color=True):
        return self.render_prepared(
            (self.prepare(mesh) for mesh in meshes), matrix, p, size, color
        )

    def render_prepared(self, parts, matrix, p, size, color=True):
        """Render uploaded parts without retaining them in the renderer."""
        torch, dr = self.torch, self.dr
        w, h = size
        with torch.inference_mode():
            mat = self.tensor(matrix)
            proj = self.tensor(p)
            zbuffer = torch.full((h, w), float("inf"), device="cuda")
            rgb = torch.ones((h, w, 3), device="cuda")
            xyz = torch.zeros((h, w, 3), device="cuda")
            for data in parts:
                faces = data["faces"]
                camera = (data["homogeneous"] @ mat.T)[None]
                rast, interpolated, covered = self.rasterize(
                    camera, faces, proj, size, local=data["vertices"]
                )
                hit = covered[0, ..., 0] & (interpolated[0, ..., 3] < zbuffer)
                if color or data["cutoff"] is not None:
                    factor = data["factor"]
                    if data["texture"] is not None:
                        uv_img, _ = dr.interpolate(data["uv"][None], rast, faces)
                        value = dr.texture(
                            data["texture"],
                            uv_img,
                            filter_mode="linear",
                            boundary_mode="wrap",
                        )
                        linear = torch.where(
                            value[..., :3] <= 0.04045,
                            value[..., :3] / 12.92,
                            ((value[..., :3] + 0.055) / 1.055) ** 2.4,
                        )
                    elif data["colors"] is not None:
                        value, _ = dr.interpolate(data["colors"][None], rast, faces)
                        linear = value[..., :3]
                    else:
                        value = torch.ones(
                            (1, h, w, 4), device=factor.device, dtype=factor.dtype
                        )
                        linear = value[..., :3]
                    linear = linear * factor[:3]
                    colors = torch.where(
                        linear <= 0.0031308,
                        12.92 * linear,
                        1.055 * linear.clamp(min=0) ** (1 / 2.4) - 0.055,
                    )
                    value = torch.cat((colors, value[..., 3:4] * factor[3]), dim=-1)
                    if data["cutoff"] is not None:
                        hit &= value[0, ..., 3] >= data["cutoff"]
                    rgb[hit] = value[0, ..., :3][hit]
                zbuffer[hit] = interpolated[0, ..., 3][hit]
                xyz[hit] = interpolated[0, ..., :3][hit]
            return [a.flip(0).cpu().numpy() for a in (rgb, xyz, zbuffer)]
