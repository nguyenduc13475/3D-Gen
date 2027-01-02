"""RAM++ tagging with native and optional supplementary open-set concepts."""

import json
import os
import sys
from pathlib import Path

from scene_web.segmentation.ram_vocabulary import (
    OPENSET_THRESHOLD,
    concepts,
    load_embeddings,
    vocabulary_id,
)


class OpenSetTagger:
    """Use the pretrained RAM++ open-set API without altering native tagging."""

    def __init__(self, model, root):
        import numpy as np
        import torch

        self.model = model
        self.names = concepts() if os.environ.get("SCENE_RAM_OPENSET", "1") != "0" else []
        self.native = {}
        self.supplementary = {}
        if self.names:
            self.native = {
                name: getattr(model, name)
                for name in ("tag_list", "label_embed", "num_class",
                             "class_threshold", "delete_tag_index")
            }
            embeddings = load_embeddings(root).to(model.label_embed)
            self.supplementary = {
                "tag_list": np.array(self.names),
                "label_embed": torch.nn.Parameter(embeddings, requires_grad=False),
                "num_class": len(self.names),
                "class_threshold": torch.full((len(self.names),), OPENSET_THRESHOLD),
                "delete_tag_index": [],
            }

    def query(self, image):
        native, _ = self.model.generate_tag(image)
        if not self.names:
            return native[0], ""
        try:
            for name, value in self.supplementary.items():
                setattr(self.model, name, value)
            supplementary = self.model.generate_tag_openset(image)
        finally:
            for name, value in self.native.items():
                setattr(self.model, name, value)
        return native[0], supplementary[0]

    def metadata(self):
        return {
            "enabled": bool(self.names),
            "concepts": self.names,
            "threshold": OPENSET_THRESHOLD if self.names else None,
            "vocabulary_id": vocabulary_id() if self.names else None,
        }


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
    tagger = OpenSetTagger(model, root)
    transform = get_transform(image_size=384)
    image = Image.open(folder / "media.png").convert("RGB")
    views = []
    tags = set()

    for line in sys.stdin:
        box = tuple(json.loads(line))
        with torch.inference_mode():
            native, supplementary = tagger.query(
                transform(image.crop(box)).unsqueeze(0).cuda()
            )
        native_tags = set(native.split(" | ")) - {""}
        supplementary_tags = set(supplementary.split(" | ")) - {""}
        active = native_tags | supplementary_tags
        tags.update(active)
        views.append({
            "box": list(box),
            "tags": sorted(active),
            "native_tags": sorted(native_tags),
            "supplementary_tags": sorted(supplementary_tags),
        })
        report = {
            "views": views,
            "tags": sorted(tags),
            "open_set": tagger.metadata(),
        }
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(output)
        print("RAM_VIEW_READY", flush=True)
