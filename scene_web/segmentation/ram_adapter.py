"""RAM++ inference using the official pretrained model and tagging API."""

import json
import sys
from pathlib import Path


def serve_tags(spec):
    root = Path(spec["root"]).resolve()
    folder = Path(spec["directory"]).resolve()
    output = folder / "ram-tags.json"
    output.unlink(missing_ok=True)
    sys.path.insert(0, str(root / "third_party/recognize-anything"))

    import torch
    from PIL import Image
    from ram import get_transform
    from ram.models import ram_plus

    model = (
        ram_plus(
            pretrained=str(root / "checkpoints/ram/ram_plus_swin_large_14m.pth"),
            image_size=384,
            vit="swin_l",
            text_encoder_type=str(root / "checkpoints/ram/tokenizer"),
        )
        .eval()
        .cuda()
    )
    transform = get_transform(image_size=384)
    image = Image.open(folder / "media.png").convert("RGB")
    views = []
    tags = set()

    for line in sys.stdin:
        box = tuple(json.loads(line))
        with torch.inference_mode():
            english, _ = model.generate_tag(
                transform(image.crop(box)).unsqueeze(0).cuda()
            )
        active = set(english[0].split(" | ")) - {""}
        tags.update(active)
        views.append({"box": list(box), "tags": sorted(active)})
        report = {"views": views, "tags": sorted(tags)}
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(output)
        print("RAM_VIEW_READY", flush=True)
