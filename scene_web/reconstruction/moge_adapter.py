"""Single-image geometry estimation using MoGe-2."""

from pathlib import Path

import numpy as np
from PIL import Image


def estimate_geometry(spec):
    import torch
    from moge.model.v2 import MoGeModel

    folder = Path(spec["directory"])
    root = Path(spec["root"])

    model = MoGeModel.from_pretrained(root / "checkpoints/moge/model.pt").cuda().eval()

    image = np.array(Image.open(folder / "media.png").convert("RGB"))

    h, w = image.shape[:2]

    rgb = torch.from_numpy(image).cuda().float().permute(2, 0, 1) / 255.0

    prediction = model.infer(
        rgb,
        resolution_level=9,
        use_fp16=True,
        force_projection=True,
        apply_mask=True,
    )

    data = {key: value.cpu().numpy() for key, value in prediction.items()}

    data["intrinsics"] = (
        np.array(
            [
                [w, 0, -0.5],
                [0, h, -0.5],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        @ data["intrinsics"]
    )

    np.savez_compressed(folder / "geometry.npz", **data)
